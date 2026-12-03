"""
pt_extract.py — опыт PT, шаг 1 из 2: прогон сетей по сценам и сохранение ВСЕЙ сетки токенов последнего слоя.
Добавлено 3.12.2026. Шаг 2 — pt_probe.py (пробы и правила; сетей не запускает).

ЗАЧЕМ: кэш мер опыта E (e_measure_full*.py) хранит только CLS и СРЕДНЕЕ по дальнему фону. Для позиционной
пробы нужна сетка: каждый токен на своём месте. Здесь сохраняются все токены последнего слоя.

ЧТО СЧИТАЕТСЯ «ПОСЛЕДНИМ СЛОЕМ» (как в статье и в прежних кэшах, чтобы числа R0 совпали):
  выход последнего блока трансформера (поток остатка, ДО финальной нормализации) — run_layers(...)[число блоков]
  из extract.py. Так считали many_nets.py / e_measure_full*.py (ViT-Tiny, DINOv2) и extract.py (DINO, CLIP:
  acts_v2*/L12.npy). Проверка 3: norm(наш последний слой) = forward_features самой сети (< 1e-3).

СЕТИ:
  tiny — 24 ViT-Tiny эпохи 40 (условия 1, 2, 3, 6, 7, 8 × зёрна 0–3; чекпойнты в ~/binding-vit-data/kaggle_*)
         + 3 случайные ViT-Tiny (зёрна 100–102, как в e_measure_full.py); наборы data_v2, data_A_left, data_A_up.
  big  — DINO ViT-B/16 и CLIP ViT-B/16 (загрузка как в extract.py), DINOv2-B/14 без регистров и с регистрами
         (timm, img_size=224, как в many_nets.py) + по одной случайной сети каждой архитектуры (seed 0);
         наборы data_A_left, data_A_up.

СОХРАНЯЕТ (в ~/binding-vit-data/pt/<сеть>/):
  <набор>.npy      — float16 [сцены, 2 (S, Sp), токены, D]: все токены последнего слоя (служебные + патчи)
  <набор>_L00.npy  — то же для входа в первый блок (только у сетей проверки 1: tiny c1_s0, tiny rand100, DINO,
                     DINOv2-reg-B; только наборы A)
  info.json        — сеть, веса, отпечаток, md5 чекпойнта, число служебных токенов, сетка, наборы, время.

ВСТРОЕННЫЕ ПРОВЕРКИ:
  3. Наш пошаговый прогон = forward_features (макс. разница < 1e-3) — на первой пачке каждой сети.
  7. Отпечаток весов печатается; случайные сети отличаются от обученных той же архитектуры.
 13. Чекпойнт: условие, зерно в файле = запрошенным; эпоха = 40.
 (Проверка 1 — L00: токены дальнего фона S = Sp до бита и пробы ровно 50% — делается в pt_probe.py.)

ЗАПУСК (из папки binding-vit):
  caffeinate -i python pt_extract.py --part tiny 2>&1 | tee pt_extract_tiny_log.txt
  caffeinate -i python pt_extract.py --part big  2>&1 | tee pt_extract_big_log.txt
  Уже готовые сети пропускаются (можно перезапускать после обрыва).
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
from PIL import Image

import extract as ex

DATA_ROOT = os.path.expanduser("~/binding-vit-data")
OUT = os.path.join(DATA_ROOT, "pt")
TINY_DIR = {**{(c, s): "kaggle_s1" for c in (1, 2, 3) for s in (0, 1)},
            **{(c, s): "kaggle_s2" for c in (1, 2, 3) for s in (2, 3)},
            **{(8, s): "kaggle_r8" for s in range(4)},
            **{(c, 0): "kaggle_v4_c67s0" for c in (6, 7)},
            **{(c, s): "kaggle_c67_s12" for c in (6, 7) for s in (1, 2)},
            **{(c, 3): "kaggle_c67_s3" for c in (6, 7)}}
CONDS = (1, 2, 3, 6, 7, 8)
TINY_RAND = (100, 101, 102)
SETS_TINY = ("data_v2", "data_A_left", "data_A_up")
SETS_BIG = ("data_A_left", "data_A_up")
DINOV2 = {"dinov2_b": "vit_base_patch14_dinov2.lvd142m", "dinov2reg_b": "vit_base_patch14_reg4_dinov2.lvd142m"}
L00_NETS = {"tiny_c1_s0", "tiny_rand100", "dino_b", "dinov2reg_b"}
BATCH = 64


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def timm_norm(model):
    cfg = model.pretrained_cfg
    return torch.tensor(cfg["mean"]).view(3, 1, 1), torch.tensor(cfg["std"]).view(3, 1, 1)


def img_timm(path, mean, std):
    im = Image.open(path).convert("RGB")
    assert im.size == (224, 224)
    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0
    return (x - mean) / std


def tiny_model(seed, n_out=100):
    import timm
    torch.manual_seed(seed)
    return timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=n_out)


def net_list(part):
    """[(тег, загрузчик, наборы, вид картинки)] — загрузчик возвращает (модель, описание, доп. сведения)."""
    nets = []
    if part == "tiny":
        for c in CONDS:
            for s in range(4):
                path = os.path.join(DATA_ROOT, TINY_DIR[(c, s)], "e_full", f"c{c}_s{s}", "ep40.pt")

                def load(path=path, c=c, s=s):
                    ck = torch.load(path, map_location="cpu", weights_only=False)
                    m = tiny_model(0, ck.get("n_out", 100))
                    m.load_state_dict(ck["model"])
                    good = ck.get("cond") == c and ck.get("seed") == s and ck.get("epoch") == 40
                    return m, f"ViT-Tiny условие {c}, зерно {s}, эпоха {ck.get('epoch')}", dict(
                        ckpt=path, ckpt_md5=md5(path), check13=bool(good), n_out=ck.get("n_out", 100),
                        n_classes=len(ck.get("classes", [])), amp=ck.get("amp"), gpu=ck.get("gpu"))
                nets.append((f"tiny_c{c}_s{s}", load, SETS_TINY, "timm"))
        for r in TINY_RAND:
            nets.append((f"tiny_rand{r}", lambda r=r: (tiny_model(r), f"СЛУЧАЙНАЯ ViT-Tiny, seed {r}", {}), SETS_TINY, "timm"))
    else:
        nets.append(("dino_b", lambda: ex.load_model("dino")[:2] + ({},), SETS_BIG, "dino"))
        nets.append(("clip_b", lambda: ex.load_model("clip")[:2] + ({},), SETS_BIG, "clip"))
        for tag, name in DINOV2.items():
            def load(name=name, seed=None):
                import timm
                if seed is not None:
                    torch.manual_seed(seed)
                m = timm.create_model(name, pretrained=seed is None, img_size=224)
                return m, (f"обученная {name}" if seed is None else f"СЛУЧАЙНАЯ {name.split('.')[0]}, seed {seed}"), {}
            nets.append((tag, load, SETS_BIG, "timm"))
        nets.append(("dino_b_rand0", lambda: ex.load_model("dino", 0)[:2] + ({},), SETS_BIG, "dino"))
        nets.append(("clip_b_rand0", lambda: ex.load_model("clip", 0)[:2] + ({},), SETS_BIG, "clip"))
        for tag, name in DINOV2.items():
            def load_r(name=name):
                import timm
                torch.manual_seed(0)
                return timm.create_model(name, pretrained=False, img_size=224), f"СЛУЧАЙНАЯ {name.split('.')[0]}, seed 0", {}
            nets.append((f"{tag}_rand0", load_r, SETS_BIG, "timm"))
    return nets


@torch.no_grad()
def run_set(model, kind, data, device, out_file, l00_file):
    meta = [json.loads(line) for line in open(f"{data}/meta.jsonl")]
    nb = len(model.blocks)
    n_pre = 1 if kind in ("dino", "clip") else model.num_prefix_tokens
    paths = [(si, vi, f"{data}/images/{r['id']}_{v}.png") for si, r in enumerate(meta) for vi, v in enumerate(("S", "Sp"))]
    if kind == "timm":
        mean, std = timm_norm(model)
        load = lambda p: img_timm(p, mean, std)
    else:
        load = lambda p: ex.load_image(p, kind)
    A = L0 = None
    t0, d3 = time.time(), None
    for s in range(0, len(paths), BATCH):
        part = paths[s:s + BATCH]
        x = torch.stack([load(p) for _, _, p in part]).to(device)
        outs = ex.run_layers(model, x)
        last = outs[nb].float().cpu().numpy()
        if A is None:
            n_tok, D = last.shape[1], last.shape[2]
            tmp = out_file + ".part"
            A = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(meta), 2, n_tok, D))
            if l00_file:
                L0 = np.lib.format.open_memmap(l00_file + ".part", mode="w+", dtype=np.float16, shape=(len(meta), 2, n_tok, D))
            # проверка 3: наш прогон = forward_features
            if kind == "dino":                     # DINO (torch hub): model(x) = norm(последний слой)[CLS]
                ref, mine = model(x), model.norm(outs[nb])[:, 0]
            else:
                ref, mine = model.forward_features(x), model.norm(outs[nb])
            d3 = float((ref.float() - mine.float()).abs().max())
        l0 = outs[0].float().cpu().numpy() if l00_file else None
        for b, (si, vi, _) in enumerate(part):
            A[si, vi] = last[b]
            if l00_file:
                L0[si, vi] = l0[b]
        if (s // BATCH) % 20 == 0:
            print(f"      {data}: картинок {min(s + BATCH, len(paths))}/{len(paths)}  ({time.time() - t0:.0f} с)", flush=True)
    A.flush(); del A
    os.replace(out_file + ".part", out_file)
    if l00_file:
        L0.flush(); del L0
        os.replace(l00_file + ".part", l00_file)
    return dict(n_scenes=len(meta), n_pre=n_pre, check3=d3, seconds=round(time.time() - t0, 1),
                meta_md5=md5(f"{data}/meta.jsonl"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("tiny", "big"), required=True)
    ap.add_argument("--only", default="", help="через запятую: теги сетей (для проверки)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    device = ex.pick_device()
    print(f"=== PT, прогон сетей ({args.part})   {time.strftime('%Y-%m-%d %H:%M:%S')}   устройство {device}", flush=True)
    for d in (SETS_TINY if args.part == "tiny" else SETS_BIG):
        print(f"  набор {d}: meta md5 {md5(f'{d}/meta.jsonl')}", flush=True)
    only = set(x for x in args.only.split(",") if x)
    fps, ok = {}, {"3": True, "7": True, "13": True}
    for tag, loader, sets, kind in net_list(args.part):
        if only and tag not in only:
            continue
        odir = os.path.join(args.out, tag)
        os.makedirs(odir, exist_ok=True)
        info_path = os.path.join(odir, "info.json")
        if os.path.exists(info_path):
            info = json.load(open(info_path))
            if all(s in info.get("sets", {}) for s in sets):
                print(f"\n### {tag}: уже готово — пропуск", flush=True)
                fps[tag] = info["fingerprint"]
                continue
        t0 = time.time()
        model, desc, extra = loader()
        model.eval().to(device)
        fp = ex.fingerprint(model)
        fps[tag] = fp
        print(f"\n### {tag}: {desc}   отпечаток весов {fp:.4f}", flush=True)
        if "check13" in extra:
            ok["13"] &= extra["check13"]
            print(f"  чекпойнт {extra['ckpt']}  md5 {extra['ckpt_md5']}  выход {extra['n_out']}  классов {extra['n_classes']}  "
                  f"amp {extra['amp']}  GPU {extra['gpu']}  проверка 13 {'✅' if extra['check13'] else '❌'}", flush=True)
        info = dict(tag=tag, desc=desc, fingerprint=fp, kind=kind, n_blocks=len(model.blocks),
                    patch=int(model.patch_embed.proj.kernel_size[0]), **extra, sets={})
        for d in sets:
            l00 = os.path.join(odir, f"{d}_L00.npy") if (tag in L00_NETS and d != "data_v2") else None
            r = run_set(model, kind, d, device, os.path.join(odir, f"{d}.npy"), l00)
            ok["3"] &= r["check3"] < 1e-3
            print(f"  {d}: {r['n_scenes']} сцен, служебных токенов {r['n_pre']}, проверка 3 (прогон = forward_features) "
                  f"макс. разница {r['check3']:.2e} {'✅' if r['check3'] < 1e-3 else '❌'}  ({r['seconds']} с)", flush=True)
            info["sets"][d] = r
        info["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        json.dump(info, open(info_path, "w"), ensure_ascii=False, indent=1)
        print(f"  готово за {time.time() - t0:.0f} с", flush=True)
        del model
    # проверка 7: случайные сети отличаются от обученных той же архитектуры
    pairs = ([(f"tiny_rand{r}", "tiny_c1_s0") for r in TINY_RAND] if args.part == "tiny" else
             [("dino_b_rand0", "dino_b"), ("clip_b_rand0", "clip_b"), ("dinov2_b_rand0", "dinov2_b"), ("dinov2reg_b_rand0", "dinov2reg_b")])
    for a, b in pairs:
        if a in fps and b in fps:
            ok["7"] &= abs(fps[a] - fps[b]) > 1e-3
    print(f"\nИТОГ ПРОВЕРОК: 3 (прогон = forward_features) {'✅' if ok['3'] else '❌'};  7 (случайные ≠ обученные) "
          f"{'✅' if ok['7'] else '❌'};  13 (чекпойнты) {'✅' if ok['13'] else '❌'}", flush=True)
    print(f"Готово {time.strftime('%Y-%m-%d %H:%M:%S')}. Дальше: python pt_probe.py", flush=True)


if __name__ == "__main__":
    main()
