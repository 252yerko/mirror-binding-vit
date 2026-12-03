"""
pt_postnorm_check.py — РАЗВЕДОЧНЫЙ анализ после запуска PT (3.12.2026), НЕ правило регистрации.

ЗАЧЕМ: в регистрациях опыта с обучением ViT-Tiny (osf.io/ducms, osf.io/pxaz4, часть R в osf.io/dt938) написано,
что пробы и мера чувствительности к зеркалу берутся из последнего слоя ПОСЛЕ финальной нормализации. Код
(e_measure_full*.py → many_nets.run_net → extract.run_layers[число блоков]) брал их ДО неё — как у готовых сетей.
Это расхождение раскрывается в статье; здесь проверяется, меняет ли оно числа и выводы.

ЧТО ДЕЛАЕТ (24 ViT-Tiny эпохи 40 + 3 случайные; сцены статьи data_v2):
  1. Пробы «левый»/«верхний» по среднему дальнего фона (R0) и по CLS — на токенах ДО нормализации (берутся из
     ~/binding-vit-data/pt/<сеть>/data_v2.npy, их записал pt_extract.py) и ПОСЛЕ (к тем же токенам применяется
     финальная нормализация самой сети, model.norm). Пробы — те же функции, что в pt_probe.py.
  2. Чувствительность к зеркалу d(←→)/d(↑↓) на 631 симметричной сцене — до и после нормализации
     (сеть прогоняется заново на S, S отражённой ←→ и ↑↓).
  Проверка: числа «до» совпадают с e_measure_full*.csv (как проверка 6 опыта PT).
  Печатает таблицу по условиям (среднее по 4 зёрнам) и разности «после − до».

ЗАПУСК (из binding-vit): caffeinate -i python pt_postnorm_check.py 2>&1 | tee pt_postnorm_check_log.txt
"""
import argparse
import copy
import csv
import os
import time

import numpy as np
import torch
from PIL import Image

import flip_test as ft
import pt_extract as pe
import pt_probe as pp

PT_DIR = pp.PT_DIR
DATA = "data_v2"


def probes(A, groups, folds, n_pre):
    """R0 (среднее дальнего фона) и CLS, «левый» и «верхний» — как в pt_probe.job."""
    n_sc = len(groups)
    out, warn = {}, [0]
    for q in ("left", "upper"):
        Xc = np.asarray(A[:, :, 0], dtype=np.float32).reshape(2 * n_sc, -1)
        yt = np.array([[g["ans"][q][v][0] for v in ("S", "Sp")] for g in groups]).reshape(-1)
        yr = np.array([[g["ans"][q][v][1] for v in ("S", "Sp")] for g in groups]).reshape(-1)
        sc = np.repeat(np.arange(n_sc), 2)
        s = np.zeros(2 * n_sc)
        for f in range(pp.N_FOLDS):
            te = folds[sc] == f
            s[te] = pp.score(pp.fit(pp.C_MAIN, Xc[~te], yt[~te], warn), Xc[te], yt[te], yr[te])
        out[f"CLS|{q}"] = float(np.nanmean(pp.per_scene(s, sc, n_sc)))
        tk, scn, vr = pp.tokens(A, groups, "far", n_pre)
        r, _, _ = pp.run_group(tk, scn, vr, groups, "far", q, folds, n_sc, 14, ("mean",), False, warn, None, "")
        out[f"R0|{q}"] = float(np.nanmean(r["mean"]))
    return out, warn[0]


@torch.no_grad()
def apply_norm(norm, A):
    B = np.empty(A.shape, dtype=np.float32)
    for s in range(0, A.shape[0], 100):
        x = torch.from_numpy(np.asarray(A[s:s + 100], dtype=np.float32))
        B[s:s + 100] = norm(x).numpy()
    return B


@torch.no_grad()
def mirror_ratio(model, meta, device):
    sym = [r for r in meta if all(o["shape"] in ft.SYM_SHAPES for o in r["objects"])]
    mean, std = pe.timm_norm(model)
    norm_cpu = copy.deepcopy(model.norm).cpu().float()
    nb = len(model.blocks)
    pre, post = {k: [] for k in range(3)}, {k: [] for k in range(3)}
    for s in range(0, len(sym), 64):
        x = torch.stack([pe.img_timm(f"{DATA}/images/{r['id']}_S.png", mean, std) for r in sym[s:s + 64]])
        for k, xx in enumerate((x, x.flip(3), x.flip(2))):
            h = pe.ex.run_layers(model, xx.to(device))[nb].float().cpu()
            pre[k].append(h[:, model.num_prefix_tokens:].mean(1))
            post[k].append(norm_cpu(h)[:, model.num_prefix_tokens:].mean(1))
    res = {}
    for nm, d in (("pre", pre), ("post", post)):
        P = [torch.cat(d[k]).numpy().astype(np.float64) for k in range(3)]
        dlr, dud = float(ft.cos_dist(P[0], P[1]).mean()), float(ft.cos_dist(P[0], P[2]).mean())
        res[nm] = dlr / dud
    return res, len(sym)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="через запятую: теги сетей (для проверки в облаке)")
    args = ap.parse_args()
    only = set(x for x in args.only.split(",") if x)
    t0 = time.time()
    device = pe.ex.pick_device()
    print(f"=== Проверка «до / после финальной нормализации» (разведочно, после запуска)   {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    meta, colors, groups, G = pp.scene_groups(DATA, 16)
    folds = np.random.default_rng(0).permutation(len(meta)) % pp.N_FOLDS
    rows = []
    for tag, loader, sets, kind in pe.net_list("tiny"):
        if only and tag not in only:
            continue
        model, desc, extra = loader()
        model.eval().to(device)
        A = np.load(os.path.join(PT_DIR, tag, f"{DATA}.npy"), mmap_mode="r")
        pre, w1 = probes(A, groups, folds, 1)
        post, w2 = probes(apply_norm(copy.deepcopy(model.norm).cpu().float(), A), groups, folds, 1)
        mr, n_sym = mirror_ratio(model, meta, device)
        row = dict(tag=tag, **{f"pre_{k}": v for k, v in pre.items()}, **{f"post_{k}": v for k, v in post.items()},
                   ratio_pre=mr["pre"], ratio_post=mr["post"], warn=w1 + w2)
        # сверка «до» с e_measure_full*.csv
        try:
          if tag.startswith("tiny_c"):
            c, s = int(tag.split("_")[1][1:]), int(tag.split("_")[2][1:])
            fn = f"e_measure_full{'_c67' if c in (6, 7) else ''}_c{c}_s{s}.csv"
            ref = [r for r in csv.DictReader(open(fn)) if r["epoch"] == "40"][0]
          else:
            ref = [r for r in csv.DictReader(open("e_measure_full_c1_s0.csv")) if r["point"] == "random" and r["seed"] == tag[-3:]][0]
          row["ref_left"], row["ref_upper"], row["ref_ratio"] = float(ref["left"]), float(ref["upper"]), float(ref["ratio"])
        except (FileNotFoundError, IndexError):
          row["ref_left"] = row["ref_upper"] = row["ref_ratio"] = float("nan")
        rows.append(row)
        print(f"  {tag}: R0 L {pre['R0|left'] * 100:.2f} → {post['R0|left'] * 100:.2f}  U {pre['R0|upper'] * 100:.2f} → {post['R0|upper'] * 100:.2f}  "
              f"CLS L {pre['CLS|left'] * 100:.2f} → {post['CLS|left'] * 100:.2f}  U {pre['CLS|upper'] * 100:.2f} → {post['CLS|upper'] * 100:.2f}  "
              f"зеркало {mr['pre']:.3f} → {mr['post']:.3f}  (статья: L {row['ref_left'] * 100:.2f}, U {row['ref_upper'] * 100:.2f}, "
              f"зеркало {row['ref_ratio']:.3f}; симм. сцен {n_sym})", flush=True)
        del model
    with open("pt_postnorm_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nСВОДКА (среднее по 4 зёрнам; «до» → «после» нормализации):", flush=True)
    for c in pe.CONDS:
        rs = [r for r in rows if r["tag"].startswith(f"tiny_c{c}_")]
        if not rs:
            continue
        m = lambda k: np.mean([r[k] for r in rs])
        print(f"  условие {c}: «левый» {m('pre_R0|left') * 100:.1f} → {m('post_R0|left') * 100:.1f}   «верхний» {m('pre_R0|upper') * 100:.1f} → "
              f"{m('post_R0|upper') * 100:.1f}   CLS L {m('pre_CLS|left') * 100:.1f} → {m('post_CLS|left') * 100:.1f}  U {m('pre_CLS|upper') * 100:.1f} → "
              f"{m('post_CLS|upper') * 100:.1f}   зеркало {m('ratio_pre'):.3f} → {m('ratio_post'):.3f}", flush=True)
    d_pre = max(max(abs(r["pre_R0|left"] - r["ref_left"]), abs(r["pre_R0|upper"] - r["ref_upper"])) for r in rows) * 100
    d_rat = max(abs(r["ratio_pre"] / r["ref_ratio"] - 1) for r in rows)
    d_post = max(max(abs(r["post_R0|left"] - r["pre_R0|left"]), abs(r["post_R0|upper"] - r["pre_R0|upper"])) for r in rows) * 100
    print(f"\nСверка «до» со статьёй: пробы макс. {d_pre:.2f} п.п., зеркало макс. относит. {d_rat:.3%}", flush=True)
    print(f"Макс. |после − до| по R0: {d_post:.2f} п.п.;  предупреждений: {sum(r['warn'] for r in rows)}", flush=True)
    print(f"Готово за {time.time() - t0:.0f} с → pt_postnorm_check.csv", flush=True)


if __name__ == "__main__":
    main()
