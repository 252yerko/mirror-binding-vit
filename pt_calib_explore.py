"""
pt_calib_explore.py — РАЗВЕДОЧНЫЙ анализ после запуска PT (3.12.2026), НЕ правило регистрации.

ЗАЧЕМ (холодная рецензия v6, п. 3.3): позиционная проба R3 по построению содержит среднее R0, но читала «верхний»
на 1–6 п.п. ХУЖЕ R0. В зарегистрированном прогоне внутренняя проверка всегда выбирала C = 0,1 — верхнюю границу
сетки {0,001; 0,01; 0,1}. Значит, проба, вероятно, была пере-регуляризована (C слишком мало), а не переобучена.
Здесь проверяется калибровка: та же проба R3 с более широкой сеткой C и с большим числом главных компонент.

ВАРИАНТЫ (те же сцены, фолды, балл и токены, что в pt_probe.py; меняются только настройки пробы):
  V0  R3 как зарегистрировано: PCA 32, C из {0,001; 0,01; 0,1} — берётся из pt_scores (на тестовых данных пересчёт
      совпал с зарегистрированным точно; здесь для проверки пересчитывается R0 и сверяется с pt_scores)
  V1  R3, PCA 32, C из {0,1; 1; 10}
  V2  R3, PCA 64, C из {0,1; 1; 10}
  и R0 (среднее, C = 0,1) — для сравнения.
СЕТИ: DINO, CLIP, DINOv2, DINOv2-reg и их случайные (DINO = CLIP, DINOv2 = DINOv2-reg по весам); ViT-Tiny условий 1 и 7
      (зерно 0; --all_tiny — все 4) и случайная seed 100.
Критерий калибровки (из рецензии): «верхний» у R3 не хуже R0.

ЗАПУСК (из binding-vit): caffeinate -i python pt_calib_explore.py --jobs 4 2>&1 | tee pt_calib_explore_log.txt
  (долго: C = 10 на тысячах признаков сходится медленно; прерывать можно — готовые пары пропускаются при перезапуске)
  → pt_calib_explore.csv; готовые пары пропускаются (папка pt_calib/).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse
import csv
import glob
import json
import time

import numpy as np

import pt_probe as pp

NETS = ["dino_b", "clip_b", "dinov2_b", "dinov2reg_b", "dino_b_rand0", "dinov2_b_rand0",
        "tiny_c1_s0", "tiny_c7_s0", "tiny_rand100"]          # по умолчанию; --all_tiny добавляет зёрна 1–3
MORE_TINY = [f"tiny_c{c}_s{s}" for c in (1, 7) for s in (1, 2, 3)]
VARIANTS = {"V1": (32, (0.1, 1.0, 10.0)), "V2": (64, (0.1, 1.0, 10.0))}   # новые варианты; V0 = зарегистрированная R3
ALL = ["V0"] + list(VARIANTS)
OUT = "pt_calib"


def one(tag, data):
    t0 = time.time()
    info = json.load(open(os.path.join(pp.PT_DIR, tag, "info.json")))
    P, n_pre = info["patch"], info["sets"][data]["n_pre"]
    meta, colors, groups, G = pp.scene_groups(data, P)
    n_sc = len(meta)
    folds = np.random.default_rng(0).permutation(n_sc) % pp.N_FOLDS
    A = np.load(os.path.join(pp.PT_DIR, tag, f"{data}.npy"), mmap_mode="r")
    q = pp.SET_QUERY[data][0]
    toks, scene, ver = pp.tokens(A, groups, "far", n_pre)
    res, chosen = {}, {}
    warn = [0]
    r, _, _ = pp.run_group(toks, scene, ver, groups, "far", q, folds, n_sc, G, ("mean",), False, warn, None, tag)
    res["R0"] = r["mean"]
    reg = np.load(os.path.join(pp.SCORES, f"{tag}__{data}.npz"))
    assert np.allclose(reg[f"R0|{q}"], res["R0"], equal_nan=True), f"{tag} {data}: R0 не воспроизвёлся"
    res["V0"] = reg[f"R3|{q}"]          # зарегистрированная R3 (воспроизводится точно, проверено 3.12 на тестовых данных)
    for name, (dim, grid) in VARIANTS.items():
        pp.PCA_DIM, pp.C_GRID = dim, grid
        r, ch, evr = pp.run_group(toks, scene, ver, groups, "far", q, folds, n_sc, G, ("both",), True, warn, None, tag)
        res[name], chosen[name] = r["both"], (ch["both"], evr)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"{tag}__{data}.npz"), **res)
    json.dump({"chosen": chosen, "warn": warn[0], "seconds": round(time.time() - t0)}, open(os.path.join(OUT, f"{tag}__{data}.json"), "w"))
    return (f"  {tag} × {data} ({q}): R0 {np.nanmean(res['R0']) * 100:.1f}  " +
            f"V0 {np.nanmean(res['V0']) * 100:.1f}  " + "  ".join(f"{k} {np.nanmean(res[k]) * 100:.1f} (C {sorted(set(chosen[k][0]))}, PCA {chosen[k][1] * 100:.0f}%)" for k in VARIANTS) +
            f"  предупр. {warn[0]}  ({time.time() - t0:.0f} с)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--all_tiny", action="store_true", help="ещё зёрна 1–3 условий 1 и 7 (дольше)")
    args = ap.parse_args()
    nets = NETS + (MORE_TINY if args.all_tiny else [])
    print(f"=== Калибровка позиционной пробы (разведочно, после запуска)   {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    have = [t for t in nets if os.path.exists(os.path.join(pp.PT_DIR, t, "info.json"))]
    todo = [(t, d) for t in have for d in ("data_A_left", "data_A_up") if not os.path.exists(os.path.join(OUT, f"{t}__{d}.npz"))]
    print(f"пар к расчёту: {len(todo)}", flush=True)
    for d, P in {(d, json.load(open(os.path.join(pp.PT_DIR, t, 'info.json')))['patch']) for t, d in todo}:
        pp.scene_groups(d, P)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(args.jobs) as ex:
        for f in as_completed([ex.submit(one, t, d) for t, d in todo]):
            print(f.result(), flush=True)
    rows = []
    print("\nСВОДКА (ViT-Tiny — среднее по 4 зёрнам на уровне сцен):", flush=True)
    groups = [("DINO", ["dino_b"]), ("CLIP", ["clip_b"]), ("DINOv2", ["dinov2_b"]), ("DINOv2-reg", ["dinov2reg_b"]),
              ("random DINO/CLIP", ["dino_b_rand0"]), ("random DINOv2", ["dinov2_b_rand0"]),
              ("ViT-Tiny c1", [f"tiny_c1_s{s}" for s in range(4)]), ("ViT-Tiny c7", [f"tiny_c7_s{s}" for s in range(4)]),
              ("random ViT-Tiny", ["tiny_rand100"])]
    for name, tags in groups:
        tags = [t for t in tags if all(os.path.exists(os.path.join(OUT, f"{t}__{d}.npz")) for d in ("data_A_left", "data_A_up"))]
        if not tags:
            continue
        line = [f"{name} (n = {len(tags)})"]
        for d, q in (("data_A_left", "L"), ("data_A_up", "U")):
            arr = {k: np.nanmean(np.stack([np.load(os.path.join(OUT, f"{t}__{d}.npz"))[k] for t in tags]), 0) for k in ["R0"] + ALL}
            for k, v in arr.items():
                m, lo, hi = pp.boot(v)
                rows.append([name, q, k, f"{m:.3f}", f"{lo:.3f}", f"{hi:.3f}"])
            dl = {k: pp.boot(arr[k] - arr["R0"]) for k in ALL}
            line.append(f"{q}: R0 {np.nanmean(arr['R0']) * 100:.1f} | " + " | ".join(f"{k} {np.nanmean(arr[k]) * 100:.1f} (Δ {dl[k][0]:+.1f} [{dl[k][1]:+.1f}; {dl[k][2]:+.1f}])" for k in ALL))
        print("  " + "   ".join(line), flush=True)
    with open("pt_calib_explore.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["net", "axis", "reader", "acc_pp", "ci_lo", "ci_hi"])
        w.writerows(rows)
    print(f"\nГотово {time.strftime('%Y-%m-%d %H:%M:%S')} → pt_calib_explore.csv", flush=True)


if __name__ == "__main__":
    main()
