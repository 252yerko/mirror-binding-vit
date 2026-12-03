"""
generate_aligned.py — опыт PT: сцены «выровненные близнецы». Добавлено 3.12.2026.

ЗАЧЕМ (рецензия эксперта на v5.2, п. 2; урок опыта P):
  В опыте P позиционная проба могла ответить «левый», пользуясь только вертикальной информацией:
  маска дальнего фона выдаёт, где стоят близнецы, и если сеть хранит цвет «по строкам», проба
  по маске узнаёт, на какой высоте левый близнец, и берёт цвет этой строки. Поэтому правило P1
  считалось на маленьком подмножестве (близнецы почти на одной высоте), и сравнение со средним шло
  на разных сценах. Здесь ловушка закрыта самими сценами:
    набор A← (--axis row): центры близнецов РОВНО на одной высоте → высота не различает близнецов,
                           «левого» можно прочитать только из информации «лево–право»;
    набор A↑ (--axis col): центры близнецов РОВНО на одной вертикали → то же для «верхнего».
  Все считыватели обучаются и проверяются на одних и тех же сценах.

ЧТО ТАК ЖЕ, КАК В data_v2 (generate_v2.py не меняется, функции берутся из него):
  формы, 6 цветов, размеры (диаметр 34–44 px), зазор, фон, 2–4 объекта, близнецы — объекты 0 и 1
  (одна форма, один размер), рисование «штампом» в целых координатах, все проверки генератора
  (никто не налез, площади близнецов равны, в S и Sp одинаковое число пикселей каждого цвета).
ЧТО ИНАЧЕ:
  только расстановка близнецов (общая высота или общая вертикаль); остальные объекты — случайно,
  как в v2; картинок две — S и Sp (Sr не нужна); поле "aligned" в meta.jsonl.

ЗАПУСК (из папки binding-vit; сетей не запускает):
  python generate_aligned.py --axis row --out data_A_left --seed 21
  python generate_aligned.py --axis col --out data_A_up   --seed 22
"""
import argparse
import json
import math
import os
import random

import numpy as np
from PIL import Image

from generate import COLORS, MIN_GAP, OBJ_SIZE, SHAPES, SIZE, patches_of
from generate_v2 import REACH, SET_SIZES_V2, color_counts, draw_scene_v2, sprite

VERSIONS = ["S", "Sp"]


def place_aligned(radii, axis, rng, tries=2000):
    """Близнецы (радиусы[0] = радиусы[1]) — на одной высоте (row) или одной вертикали (col), центры целые."""
    r = radii[0]
    lo, hi = math.ceil(REACH * r + 2), math.floor(SIZE - REACH * r - 2)
    need = REACH * (2 * r) + MIN_GAP                      # то же условие «не налезают», что в v2
    for _ in range(tries):
        common = rng.randint(lo, hi)
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        if abs(a - b) <= need:
            continue
        t0, t1 = ((a, common), (b, common)) if axis == "row" else ((common, a), (common, b))
        placed = [(t0[0], t0[1], r), (t1[0], t1[1], r)]
        for rr in radii[2:]:
            lo2, hi2 = math.ceil(REACH * rr + 2), math.floor(SIZE - REACH * rr - 2)
            for _ in range(300):
                cx, cy = rng.randint(lo2, hi2), rng.randint(lo2, hi2)
                if all(math.hypot(cx - p[0], cy - p[1]) > REACH * (rr + p[2]) + MIN_GAP for p in placed):
                    placed.append((cx, cy, rr))
                    break
        if len(placed) == len(radii):
            return placed
    raise RuntimeError("не удалось разместить объекты")


def make_scene(n, axis, rng):
    twin_shape = rng.choice(SHAPES)
    other_shapes = rng.sample([s for s in SHAPES if s != twin_shape], n - 2)
    shapes = [twin_shape, twin_shape] + other_shapes
    colors = rng.sample(list(COLORS), n)                   # все разные
    r_twin = rng.uniform(*OBJ_SIZE) / 2
    radii = [r_twin, r_twin] + [rng.uniform(*OBJ_SIZE) / 2 for _ in range(n - 2)]
    pos = place_aligned(radii, axis, rng)
    objs = [dict(shape=s, color=c, cx=p[0], cy=p[1], r=p[2]) for s, c, p in zip(shapes, colors, pos)]
    objs_sp = [dict(o) for o in objs]
    objs_sp[0]["color"], objs_sp[1]["color"] = objs[1]["color"], objs[0]["color"]
    return objs, objs_sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", choices=("row", "col"), required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(f"{args.out}/images", exist_ok=True)
    os.makedirs(f"{args.out}/masks", exist_ok=True)
    with open(f"{args.out}/meta.jsonl", "w") as meta:
        for k in range(args.n):
            n = rng.choice(SET_SIZES_V2)
            objs, objs_sp = make_scene(n, args.axis, rng)
            img, mask = draw_scene_v2(objs)
            img_sp, _ = draw_scene_v2(objs_sp)
            m = np.asarray(mask)
            for i, o in enumerate(objs):
                assert (m == i + 1).sum() == (np.asarray(sprite(o["shape"], o["r"])[0]) > 0).sum(), \
                    f"сцена {k}: объект {i} перекрыт другим"
            assert (m == 1).sum() == (m == 2).sum(), f"сцена {k}: у близнецов разная площадь"
            assert color_counts(img) == color_counts(img_sp), f"сцена {k}: в S и Sp разное количество цветов"
            c0, c1 = (objs[0]["cx"], objs[0]["cy"]), (objs[1]["cx"], objs[1]["cy"])
            if args.axis == "row":
                assert c0[1] == c1[1] and c0[0] != c1[0], f"сцена {k}: близнецы не на одной высоте"
            else:
                assert c0[0] == c1[0] and c0[1] != c1[1], f"сцена {k}: близнецы не на одной вертикали"
            sid = f"{k:04d}"
            img.save(f"{args.out}/images/{sid}_S.png")
            img_sp.save(f"{args.out}/images/{sid}_Sp.png")
            mask.save(f"{args.out}/masks/{sid}.png")
            meta.write(json.dumps(dict(
                id=sid, set_size=n, versions=VERSIONS, twins=[0, 1], twin_shape=objs[0]["shape"], swapped=[0, 1],
                aligned=args.axis,
                objects=[dict(shape=o["shape"], color=o["color"], color_Sp=p["color"], r=round(o["r"], 2),
                              center=[o["cx"], o["cy"]],
                              bbox=[round(o["cx"] - o["r"]), round(o["cy"] - o["r"]),
                                    round(o["cx"] + o["r"]), round(o["cy"] + o["r"])],
                              patches16=patches_of(m, i + 1))
                         for i, (o, p) in enumerate(zip(objs, objs_sp))])) + "\n")
            if (k + 1) % 500 == 0:
                print(f"  {k + 1}/{args.n} сцен", flush=True)
    pad, kk = 8, min(12, args.n)
    sheet = Image.new("RGB", (2 * SIZE + 3 * pad, kk * (SIZE + pad) + pad), (255, 255, 255))
    for i in range(kk):
        for j, v in enumerate(VERSIONS):
            sheet.paste(Image.open(f"{args.out}/images/{i:04d}_{v}.png"), (pad + j * (SIZE + pad), pad + i * (SIZE + pad)))
    sheet.save(f"{args.out}/preview.png")
    print(f"Готово: {args.n} сцен × 2 картинки (S, Sp) в '{args.out}/', выравнивание: "
          f"{'одна высота (A←)' if args.axis == 'row' else 'одна вертикаль (A↑)'}. Проверки генератора пройдены.")


if __name__ == "__main__":
    main()
