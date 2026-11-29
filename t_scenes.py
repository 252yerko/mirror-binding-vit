"""
t_scenes.py — опыт T: транспонированные сцены. Добавлено 21.11 (реестр 331–332, ставка Ерназара — до кода).

ВОПРОС ОПЫТА:
  Разрыв «верхний − левый» (дальний фон, последний слой) — свойство сети или свойство наших сцен?
  Сцены не совсем одинаковы по осям (центры объектов: по горизонтали 120 ± 49 px, по вертикали 108 ± 52 px).
  Каждую сцену транспонируем (x <-> y, отражение по главной диагонали) вместе с маской и разметкой. Тогда «верхний»
  близнец исходной сцены становится «левым», а «левый» — «верхним».
  Если асимметрию создаёт сеть, на транспонированных сценах «верхний» снова читается лучше («разрыв» > 0).
  Если её создают сцены, разрыв меняет знак.

СЕТИ: 4 сети опыта npvs5 (timm, вход 224): DINO B/16, CLIP-OpenAI B/16, DeiT III B/16, DINOv2-reg B/14;
  у каждой — случайная сеть той же архитектуры (seed 0, как в many_nets.py).
МЕРА: ровно как в опросе 24 сетей (many_nets.py, osf.io/xyedr): обычная проба (StandardScaler + логрег C = 0,1,
  5 фолдов по сценам), дальний фон (пустые патчи, зазор до близнеца >= 3 патчей при патче 16 и >= 4 при патче 14),
  последний слой до финальной нормы, все 2000 сцен (S и Sp), 95% бутстрэп по сценам (1000, seed 0).
  Разрыв на обычных сценах берётся тем же кодом из кэша опроса (~/binding-vit-data/many_nets/) — это проверка 9.

ПРАВИЛО T1 (для каждой обученной сети; записано до запуска):
  «свойство сети»     — нижняя граница 95% ДИ разрыва на транспонированных сценах > 0
                         и разрыв_T >= 0,5 × разрыв на обычных сценах;
  «свойство картинок» — верхняя граница 95% ДИ разрыва_T < 0;
  иначе               — «смешанно».
ОБЩИЙ ВЫВОД: «свойство сети», если так у 3 или 4 сетей из 4; «свойство картинок», если так у 3 или 4;
  иначе «смешанно».
СПРАВКА (не правила): отношение d(←→)/d(↑↓) на транспонированных сценах; R; разрыв по CLS.

СТАВКИ ЕРНАЗАРА (реестр 332, 21.11 10:03, до кода): 332a «свойство сети» у всех 4; 332b разрыв_T у DINO
  в [15; 22] п.п.; 332c у CLIP в [5; 12] п.п.; 332d общий вывод «свойство сети» (округление до 0,1 п.п.).

ВСТРОЕННЫЕ ПРОВЕРКИ (все должны пройти):
  T1. Транспонирование обратимо: дважды транспонированные картинки и маски побайтно равны исходным.
  T2. Разметка: у каждой сцены ответ «левый» транспонированной сцены = ответ «верхний» исходной (тот же близнец,
      те же цвета в S и Sp), и наоборот.
  T3. Пиксели дальнего фона в S и Sp транспонированной сцены совпадают (проверка 2 опроса, по каждой сцене).
  1, 3, 4, 5, 6, 8 — проверки many_nets.py на транспонированных сценах (L00 ровно 50%; прогон = forward_features;
      пустая картинка; симм. проба; контроль-близнец > 90%; сетка / токены / блоки).
  9. Разрыв на обычных сценах воспроизводит опрос: «левый» и «верхний» ±0,5 п.п. от many_nets.csv.
  10. Случайные сети: |разрыв_T| < 3 п.п. (в опросе порог 2 п.п. оказался слишком узким для одной сети — урок xyedr).

ЗАПУСК (из папки binding-vit):
  python t_scenes.py --make 2>&1 | tee t_scenes_make_log.txt          # data_v2T, ~1 мин
  caffeinate -i python t_scenes.py --run 2>&1 | tee t_scenes_log.txt  # ~1–2 ч на MacBook Pro M3
  -> t_scenes.csv; кэш — ~/binding-vit-data/t_scenes/.
"""

import argparse
import copy
import csv
import hashlib
import json
import os
import sys
import time
import types

import numpy as np
from PIL import Image

SRC, DST = "data_v2", "data_v2T"
NETS = [("DINO B/16", "vit_base_patch16_224.dino", "DINO", "B", 16),
        ("CLIP-OpenAI B/16", "vit_base_patch16_clip_quickgelu_224.openai", "CLIP-OpenAI", "B", 16),
        ("DeiT III B/16", "deit3_base_patch16_224.fb_in1k", "DeiT III", "B", 16),
        ("DINOv2-reg B/14", "vit_base_patch14_reg4_dinov2.lvd142m", "DINOv2-reg", "B", 14)]
G16 = 14     # сетка patches16 в meta.jsonl (патч 16 px)
FIELDS = ["name", "seed", "data", "fp", "left", "upper", "gap", "gap_lo", "gap_hi", "ratio", "ratio_lo", "ratio_hi",
          "R", "R_lo", "R_hi", "cls_gap"]


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def transpose_rec(r):
    r2 = copy.deepcopy(r)
    for o in r2["objects"]:
        x, y = o["center"]
        o["center"] = [y, x]
        x0, y0, x1, y1 = o["bbox"]
        o["bbox"] = [y0, x0, y1, x1]
        if "patches16" in o:
            o["patches16"] = sorted(int((p % G16) * G16 + p // G16) for p in o["patches16"])
    return r2


def make(args):
    meta = [json.loads(line) for line in open(f"{SRC}/meta.jsonl")]
    if args.limit:
        meta = meta[:args.limit]
    os.makedirs(f"{DST}/images", exist_ok=True)
    os.makedirs(f"{DST}/masks", exist_ok=True)
    t0 = time.time()
    ok1 = True
    for r in meta:
        sid = r["id"]
        for v in ("S", "Sp"):
            a = np.asarray(Image.open(f"{SRC}/images/{sid}_{v}.png").convert("RGB"))
            assert a.shape == (224, 224, 3), f"{sid}_{v}: размер {a.shape}"
            t = np.ascontiguousarray(a.transpose(1, 0, 2))
            Image.fromarray(t).save(f"{DST}/images/{sid}_{v}.png")
            back = np.asarray(Image.open(f"{DST}/images/{sid}_{v}.png").convert("RGB")).transpose(1, 0, 2)
            ok1 &= np.array_equal(back, a)
        m = np.asarray(Image.open(f"{SRC}/masks/{sid}.png"))
        assert m.shape == (224, 224), f"{sid}: маска {m.shape}"
        mt = np.ascontiguousarray(m.T)
        Image.fromarray(mt).save(f"{DST}/masks/{sid}.png")
        back = np.asarray(Image.open(f"{DST}/masks/{sid}.png")).T
        ok1 &= np.array_equal(back, m)
    with open(f"{DST}/meta.jsonl", "w") as fh:
        for r in meta:
            fh.write(json.dumps(transpose_rec(r)) + "\n")
    print(f"Сцен: {len(meta)}; картинок {2 * len(meta)}, масок {len(meta)}  ({time.time() - t0:.0f} с)")
    print(f"Проверка T1 (транспонирование обратимо, побайтно): {'✅' if ok1 else '⚠️ НЕ ПРОШЛА'}")

    # T2 и T3: разметка через probe_big.scene_groups (как в опросе), сетка патча 16 и 14
    import probe_big as pb
    colors = sorted({ob[k] for r in meta for ob in r["objects"] for k in ("color", "color_Sp")})
    metaT = [json.loads(line) for line in open(f"{DST}/meta.jsonl")]
    ok2 = True
    n_far = {16: [], 14: []}
    for P in (16, 14):
        G = 224 // P
        pb.FAR = 3 if P == 16 else 4
        for r, rt in zip(meta, metaT):
            pb.DATA = SRC
            _, a0 = pb.scene_groups(r, colors, p=P, g=G, check_pixels=False)
            pb.DATA = DST
            grpT, aT = pb.scene_groups(rt, colors, p=P, g=G, check_pixels=True)    # T3: падает, если пиксели различаются
            ok2 &= aT["left"] == a0["upper"] and aT["upper"] == a0["left"]
            n_far[P].append(len(grpT["far_bg"]))
    pb.DATA = SRC
    print(f"Проверка T2 (разметка: «левый»_T = «верхний», «верхний»_T = «левый»): {'✅' if ok2 else '⚠️ НЕ ПРОШЛА'}")
    print("Проверка T3 ✅ (пиксели дальнего фона S = Sp во всех транспонированных сценах — иначе программа остановилась бы)")
    for P in (16, 14):
        print(f"  дальний фон, патч {P}: в среднем {np.mean(n_far[P]):.1f} патчей на сцену (мин {min(n_far[P])})")
    cx = np.array([o["center"][0] for r in meta for o in r["objects"][:2]])
    cy = np.array([o["center"][1] for r in meta for o in r["objects"][:2]])
    print(f"Справка: центры близнецов в исходных сценах: x {cx.mean():.1f} ± {cx.std():.1f}, y {cy.mean():.1f} ± {cy.std():.1f} px")
    print(f"md5 {DST}/meta.jsonl: {md5(f'{DST}/meta.jsonl')}")


def set_data(path, mods):
    for m in mods:
        m.DATA = path


def run(args):
    import torch
    import flip_test as ft
    import probe_big as pb
    import mirror_decomp as md
    import many_nets as mn
    from extract import pick_device
    mods = (ft, pb, md, mn)
    device = pick_device()
    import timm
    print(f"Опыт T: транспонированные сцены   timm {timm.__version__}, torch {torch.__version__}")
    if args.limit:
        print("⚠️ ПРОВЕРОЧНЫЙ прогон: числа не для статьи.")
    rows = []
    checks = {}
    for data, out in ((SRC, args.cache_orig), (DST, args.cache_T)):
        set_data(data, mods)
        mn.INFO.clear()
        meta = [json.loads(line) for line in open(f"{data}/meta.jsonl")]
        if args.limit:
            meta = meta[:args.limit]
        colors = sorted({ob[k] for r in meta for ob in r["objects"] for k in ("color", "color_Sp")})
        folds_all = np.random.default_rng(0).permutation(len(meta)) % md.N_FOLDS
        os.makedirs(out, exist_ok=True)
        a = types.SimpleNamespace(out=out, limit=args.limit)
        ok = {k: True for k in ("1", "3", "4", "5", "6", "8")}
        ok["warn"] = 0
        print(f"\n======== сцены: {data} ========")
        for name, tn, fam, size, P in NETS:
            for seed in ((99 if args.test else None), 0):
                r = mn.run_net(name, tn, fam, size, P, seed, meta, a, device, colors, folds_all, ok)
                r["data"] = "T" if data == DST else "orig"
                r["seed"] = "" if seed is None else seed
                rows.append({k: r.get(k, "") for k in FIELDS})
        checks[data] = ok
    set_data(SRC, mods)
    with open(args.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nЧисла записаны в {args.csv}")
    for data, ok in checks.items():
        print(f"Проверки many_nets на {data}: " + ", ".join(f"{k} {'✅' if ok[k] else '⚠️'}" for k in ("1", "3", "4", "5", "6", "8"))
              + f"; предупреждений «не сошлось» {ok['warn']} {'✅' if ok['warn'] == 0 else '⚠️'}")
    rules(args, rows)


def rules(args, rows=None):
    if rows is None:
        rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    trained = "99" if args.test else ""
    get = lambda name, data, seed: [r for r in rows if r["name"] == name and r["data"] == data and str(r["seed"]) == seed][0]
    f = lambda x: float(x) * 100
    print("\nВЫВОД ПО ПРАВИЛУ T1 (записано до запуска):")
    verdicts = {}
    if not args.limit:
        old = {r["name"]: r for r in csv.DictReader(open(args.survey, encoding="utf-8")) if r["seed"] == ""}
    for name, *_ in NETS:
        o, t = get(name, "orig", trained), get(name, "T", trained)
        g0, gT, lo, hi = f(o["gap"]), f(t["gap"]), f(t["gap_lo"]), f(t["gap_hi"])
        if lo > 0 and gT >= 0.5 * g0:
            v = "свойство сети"
        elif hi < 0:
            v = "свойство картинок"
        else:
            v = "смешанно"
        verdicts[name] = (v, gT)
        print(f"  {name:18s} разрыв: обычные сцены {g0:5.1f} [{f(o['gap_lo']):.1f}; {f(o['gap_hi']):.1f}] п.п.;  "
              f"транспонированные {gT:5.1f} [{lo:.1f}; {hi:.1f}] п.п. («левый»_T {f(t['left']):.1f}%, «верхний»_T {f(t['upper']):.1f}%; "
              f"отношение_T {float(t['ratio']):.3f})  -> «{v}»")
        if not args.limit and name in old:
            good = abs(f(o["left"]) - f(old[name]["left"])) <= 0.5 and abs(f(o["upper"]) - f(old[name]["upper"])) <= 0.5
            print(f"      Проверка 9: «левый» {f(o['left']):.2f} / опрос {f(old[name]['left']):.2f}; «верхний» {f(o['upper']):.2f} / "
                  f"{f(old[name]['upper']):.2f}  {'✅' if good else '⚠️ проверь весь вывод'}")
    rnd = [(name, f(get(name, "T", "0")["gap"])) for name, *_ in NETS]
    ok10 = all(abs(g) < 3 for _, g in rnd)
    print("  Случайные сети, разрыв_T: " + "; ".join(f"{n} {g:+.1f}" for n, g in rnd)
          + f"  -> Проверка 10 (|разрыв_T| < 3 п.п.) {'✅' if ok10 else '⚠️ проверь весь вывод'}")
    vs = [v for v, _ in verdicts.values()]
    if vs.count("свойство сети") >= 3:
        overall = "свойство сети"
    elif vs.count("свойство картинок") >= 3:
        overall = "свойство картинок"
    else:
        overall = "смешанно"
    print(f"  ОБЩИЙ ВЫВОД: «{overall}» (свойство сети у {vs.count('свойство сети')} из 4)")
    if not args.limit and not args.test:
        hit = lambda b: "ПОПАЛ ✅" if b else "НЕ ПОПАЛ ❌"
        print("\nСТАВКИ ЕРНАЗАРА (реестр 332, 21.11 10:03):")
        print(f"  332a «свойство сети» у всех 4 -> {vs.count('свойство сети')} из 4  {hit(vs.count('свойство сети') == 4)}")
        d, c = round(verdicts['DINO B/16'][1], 1), round(verdicts['CLIP-OpenAI B/16'][1], 1)
        print(f"  332b DINO разрыв_T в [15; 22] -> {d:.1f}  {hit(15 <= d <= 22)}")
        print(f"  332c CLIP разрыв_T в [5; 12] -> {c:.1f}  {hit(5 <= c <= 12)}")
        print(f"  332d общий вывод «свойство сети» -> «{overall}»  {hit(overall == 'свойство сети')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--rules", action="store_true")
    ap.add_argument("--csv", default="t_scenes.csv")
    ap.add_argument("--survey", default="many_nets.csv")
    ap.add_argument("--cache-orig", default=os.path.expanduser("~/binding-vit-data/many_nets"))
    ap.add_argument("--cache-T", default=os.path.expanduser("~/binding-vit-data/t_scenes"))
    ap.add_argument("--limit", type=int, default=0, help="только для проверки в облаке")
    ap.add_argument("--test", action="store_true", help="только для проверки: вместо обученных — случайные seed 99")
    args = ap.parse_args()
    if args.make:
        make(args)
    if args.run:
        run(args)
    if args.rules and not args.run:
        rules(args)


if __name__ == "__main__":
    sys.exit(main())
