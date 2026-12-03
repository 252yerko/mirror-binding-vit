"""
test_pt_synth.py — проверка pt_probe.py на ИСКУССТВЕННЫХ «сетях» с известным ответом (только облако; на Мак не идёт).

Токены строятся прямо из геометрии сцены (D = 64, патч 16, CLS + 196 патчей):
  pos   — сторона только в МЕСТАХ токенов: токен фона несёт цвет БЛИЖАЙШЕГО близнеца.
          Ждём: R3 высоко (≥ 90) на обоих наборах; R0 заметно ниже; ΔL ≥ 10.
  vert  — только ВЕРТИКАЛЬНАЯ привязка: токен несёт сумму цветов близнецов, стоящих на его высоте (±24 px).
          Ждём: на data_A_left «левый» РОВНО 50,0 у R0 и R3 (ловушка маски закрыта);
          на data_A_up «верхний» высоко; на data_v2 R3 «левый» > 50 (ловушка опыта P воспроизводится).
  mean  — сторона в СРЕДНЕМ: каждый токен несёт цвет левого и цвет верхнего близнеца (без мест).
          Ждём: R0 ≈ R3 ≈ 100, ΔL ≈ 0.
  noise — без сведений о цвете близнецов. Ждём: всё ≈ 50 (дальний фон ровно 50 — шум одинаков в S и Sp).
Токены самих близнецов у всех — свой цвет + место: TW3 ≈ 100 по обеим осям.
"""
import json
import os
import sys

import numpy as np

import pt_probe as pp

D, G, P = 64, 14, 16
rng = np.random.default_rng(123)
E = rng.normal(size=(6, D)).astype(np.float32)
E2 = rng.normal(size=(6, D)).astype(np.float32)
POS = rng.normal(scale=0.5, size=(G * G, D)).astype(np.float32)
pc = np.array([((p % G) * P + 8, (p // G) * P + 8) for p in range(G * G)], dtype=float)    # центры патчей (x, y)


def build(kind, data):
    meta, colors, groups, _ = pp.scene_groups(data, P)
    ci = {c: i for i, c in enumerate(colors)}
    A = np.zeros((len(meta), 2, 1 + G * G, D), dtype=np.float32)
    for si, (r, g) in enumerate(zip(meta, groups)):
        nz = np.random.default_rng(si).normal(scale=0.3, size=(1 + G * G, D)).astype(np.float32)   # одинаков в S и Sp
        o = r["objects"]
        cen = np.array([o[0]["center"], o[1]["center"]], dtype=float)
        for vi, key in enumerate(("color", "color_Sp")):
            col = [ci[o[0][key]], ci[o[1][key]]]
            h = POS + nz[1:]
            if kind == "pos":
                d = ((pc[:, None, :] - cen[None]) ** 2).sum(-1)
                h = h + E[np.array(col)[d.argmin(1)]]
            elif kind == "vert":
                for t in range(2):
                    h = h + (np.abs(pc[:, 1] - cen[t, 1]) <= 24)[:, None] * E[col[t]]
            elif kind == "mean":
                lt = 0 if tuple(cen[0]) < tuple(cen[1]) else 1
                ut = 0 if (cen[0, 1], cen[0, 0]) < (cen[1, 1], cen[1, 0]) else 1
                h = h + E[col[lt]] + E2[col[ut]]
            A[si, vi, 0] = nz[0]
            A[si, vi, 1:] = h
            for t, idx in enumerate((g["t0"], g["t1"])):       # токены близнецов: свой цвет на своём месте
                A[si, vi, 1 + idx] = POS[idx] + E[col[t]]
    return A


def main():
    sets = ("data_A_left", "data_A_up", "data_v2")
    for kind in ("pos", "vert", "mean", "noise"):
        tag = f"syn_{kind}"
        d = os.path.join(pp.PT_DIR, tag)
        os.makedirs(d, exist_ok=True)
        info = dict(tag=tag, patch=P, sets={})
        for data in sets:
            A = build(kind, data)
            np.save(os.path.join(d, f"{data}.npy"), A.astype(np.float16))
            if kind == "noise" and data != "data_v2":
                np.save(os.path.join(d, f"{data}_L00.npy"), A.astype(np.float16))   # проверка 1 на «L00»
            info["sets"][data] = dict(n_pre=1)
        json.dump(info, open(os.path.join(d, "info.json"), "w"))
        print(f"{tag}: построено", flush=True)
    for kind in ("pos", "vert", "mean", "noise"):
        for data in ("data_A_left", "data_A_up"):
            print(pp.job(f"syn_{kind}", data), flush=True)
    # ловушка опыта P: «только вертикаль» на сценах статьи (data_v2), R3 по всем сценам
    A = np.load(os.path.join(pp.PT_DIR, "syn_vert", "data_v2.npy"), mmap_mode="r")
    meta, colors, groups, _ = pp.scene_groups("data_v2", P)
    folds = np.random.default_rng(0).permutation(len(meta)) % pp.N_FOLDS
    tk, sc, vr = pp.tokens(A, groups, "far", 1)
    r, _, _ = pp.run_group(tk, sc, vr, groups, "far", "left", folds, len(meta), G, ("mean", "both"), False, [0], None, "")
    print(f"ловушка P (vert на data_v2): «левый» R0 {np.nanmean(r['mean']) * 100:.1f}, R3 {np.nanmean(r['both']) * 100:.1f}  "
          f"(ждём R3 > 50: без выравнивания проба читает «левый» из вертикали + маски)")


if __name__ == "__main__":
    main()
