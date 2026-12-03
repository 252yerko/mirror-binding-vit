"""
probe_pos.py — опыт P: проба, которая ВИДИТ, ГДЕ стоит каждый токен дальнего фона. Добавлено 2.12.2026.

ВОПРОС ОПЫТА (из строгой рецензии v5, 2.12):
  Все главные числа статьи — из СРЕДНЕГО по токенам дальнего фона (или CLS). Среднее не знает,
  где стоит токен. Опыт «эквивариантность» (equiv_nets.py) показал: у DINO отражение слева-направо
  в основном ПЕРЕСТАВЛЯЕТ токены (K ≈ −1). Значит, сторона может храниться в том, какой токен где
  стоит, а среднее её смешивает. Тогда «DINO теряет лево-право» значило бы лишь «среднее теряет».
  Проверка: читаем те же токены дальнего фона, но так, чтобы проба знала место каждого.

ТРИ СЧИТЫВАТЕЛЯ (те же сцены, те же токены дальнего фона, те же фолды и балл, что в probe_v2.py):
  R0 «среднее»   — среднее по токенам дальнего фона (как в статье; проверка: совпадает с probe_v2).
  R1 «сетка»     — ОСНОВНОЙ. Каждый токен дальнего фона сжимается PCA до 32 чисел (PCA обучается
                   только на токенах обучающих сцен фолда) и ставится на своё место в сетке 14×14;
                   остальные места — нули. Вектор 196×32 = 6272 числа. Логрег с C, выбранным
                   внутренней 3-кратной проверкой по сценам из {0.001, 0.01, 0.1} (только на обучающих сценах).
  R2 «квадранты» — вспомогательный. Средние по токенам дальнего фона в четырёх четвертях картинки
                   (7×7 патчей), склеенные (4×768); пустая четверть — нули. Логрег C = 0.1, как R0.
  Почему уровень случайности остаётся РОВНО 50%: места токенов дальнего фона одинаковы в S и Sp, и
  их пиксели одинаковы. Любая функция пикселей дальнего фона и их мест одинакова в S и Sp → ровно
  одна из двух картинок угадана. Выше 50% — только то, что сеть записала в эти токены из других мест.
  Балл, как в probe_v2: проба (6 цветов) должна поставить цвет близнеца-«вопроса» выше цвета другого близнеца.

ЛОВУШКА, НАЙДЕННАЯ ТЕСТОМ НА ПОДДЕЛЬНЫХ ДАННЫХ (2.12, до запуска на сетях):
  Маска дальнего фона (где «дырки» вокруг близнецов) и места токенов одинаковы в S и Sp, но
  выдают, где стоят близнецы. Если сеть хранит только ВЕРТИКАЛЬНУЮ привязку (цвет «растекается»
  по строкам), проба R1 может ответить «левый» без всякой горизонтальной информации: по маске она
  знает, какой близнец левый и на какой он высоте, а цвет на этой высоте берёт из вертикальной
  привязки. В тесте «только вертикаль» R1 дал «левый» 70% при R0 50%. Поэтому правило считается
  только на сценах, где по другой оси близнецы стоят почти рядом: для «левого» — центры близнецов
  по высоте отличаются не больше чем на 16 px (один патч), для «верхнего» — по ширине не больше 16 px.
  Там высота (ширина) не различает близнецов, и прочитать «левый» («верхний») можно только из
  горизонтальной (вертикальной) информации. Проба обучается на всех сценах, точность считается на
  этих сценах (те же фолды). Числа по всем сценам печатаются как описательные.

  Второй тест показал ещё одно: базовая проба R0, обученная на всех сценах, на этих сценах может
  уходить НИЖЕ 50% (она тоже научилась пользоваться маской), поэтому сравнивать R1 с R0 на тех же
  сценах нельзя. Опорой служит число статьи: R0 по ВСЕМ сценам.

ПРАВИЛО ВЫВОДА P1 (DINO ViT-B/16, слой L12; записано ДО запуска):
  L0, U0 — «левый», «верхний» по R0 на всех сценах (как в статье: 64,9 и 83,5); g0 = U0 − L0.
  L1 — «левый» по R1 на сценах с |Δy| ≤ 16 px; U1 — «верхний» по R1 на сценах с |Δx| ≤ 16 px; g1 = U1 − L1.
  ΔL = L1 − L0, 95% интервал — бутстрэп по сценам подмножества (1000, seed 0); L0 берётся как число.
  Годность: «левый» по R1 (на тех же сценах) у каждой из трёх случайных DINO ≤ 57% (≈ 2 ст. ошибки на ~230 сценах). Иначе — «не годится» (проба читает раскладку).
  Порог заметного возврата стороны M = 10 п.п. (на ~230 сценах интервал ΔL ≈ ±6–7 п.п.):
  «сторона хранится в местах токенов» — ΔL ≥ +M, нижняя граница ΔL > 0 И g1 ≤ 0,5·g0;
  «частично в местах»                  — ΔL ≥ +M, нижняя граница ΔL > 0 И g1 > 0,5·g0;
  «стёрта, не в местах»                — верхняя граница ΔL < +M (возврат на M исключён);
  иначе «не решено».
  R2 (четверти) — только описательно: в тесте «только вертикаль» R2 дал «левый» 58,9% на подмножестве
  (утечка через маску внутри четвертей), поэтому правилом не оценивается.
  То же правило P1 — для CLIP ViT-B/16 (вспомогательное, без поправок на множественность).

ВСТРОЕННЫЕ ПРОВЕРКИ:
  1. На L00 токены дальнего фона в S и Sp совпадают до бита → R0, R1, R2 дают РОВНО 50,0%.
  2. Пиксели дальнего фона в S и Sp совпадают (probe_v2.scene_info, для каждой сцены).
  3. R0 на L12 совпадает с probe_v2.csv (DINO: «левый» 64,9, «верхний» 83,5 — до 0,05 п.п.).
  4. Число предупреждений «обучение не сошлось» печатается.
  5. PCA: доля объяснённой дисперсии 32 компонент печатается для каждого фолда.

ЗАПУСК (из папки binding-vit; активации acts_v2* лежат в ~/binding-vit-data, на них ярлыки):
  python probe_pos.py 2>&1 | tee probe_pos_log.txt                       # DINO + 3 случайные
  python probe_pos.py --acts acts_v2_clip acts_v2_clip_rand0 acts_v2_clip_rand1 acts_v2_clip_rand2 --tag clip 2>&1 | tee probe_pos_clip_log.txt
  → probe_pos[_clip].csv (все числа), probe_pos[_clip]_rules.csv (правило), _scores.npz (баллы по сценам).
"""
import argparse
import csv
import json
import time
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import probe_v2 as pv

G = 14
N_FOLDS, N_BOOT, INNER = 5, 1000, 3
C_MAIN = 0.1
C_GRID = [0.001, 0.01, 0.1]
PCA_DIM = 32
PCA_FIT_TOKENS = 60000        # случайная выборка токенов обучающих сцен для PCA (seed 0)
C_CHECK = 0.01               # R1 на L00 (проверка 1): одно C без внутренней проверки — там ответ известен (ровно 50%)
LAYERS_ALL = [0, 12]          # L00 — проверка 1; L12 — правило
LAYERS_DESC = [3, 6, 9]       # описательно, только у обученной сети и только R0, R2 (R1 — только L12: время)
QUERIES = ["left", "upper"]
READOUTS = ["R0", "R1", "R2"]
M = 10.0                      # п.п.: порог заметного возврата стороны в правиле
SAME = 16                     # px: «на одной высоте» / «в одном столбце» для правила (см. ЛОВУШКА)


def quad_of(p):
    r, c = divmod(p, G)
    return (r >= G // 2) * 2 + (c >= G // 2)       # 0 верх-лево, 1 верх-право, 2 низ-лево, 3 низ-право


def load_scenes():
    meta = [json.loads(line) for line in open(f"{pv.DATA}/meta.jsonl")]
    colors = sorted({o[k] for r in meta for o in r["objects"] for k in ("color", "color_Sp")})
    info = {}
    for q in QUERIES:
        pv.QUERY = q
        pv.GROUPS[3] = f"{q}_twin"
        info[q] = [pv.scene_info(rec, colors) for rec in meta]        # проверка 2 внутри
    far = [np.array(g["far_bg"]) - 1 for g, _ in info["left"]]       # номера патчей 0..195
    far_u = [np.array(g["far_bg"]) - 1 for g, _ in info["upper"]]
    assert all(np.array_equal(a, b) for a, b in zip(far, far_u)), "дальний фон зависит от вопроса — ошибка"
    labels = {q: [lab for _, lab in info[q]] for q in QUERIES}
    return meta, colors, far, labels


def gather(acts, layer, meta, far):
    """Токены дальнего фона каждой картинки (S, Sp) слоя layer: список [n_far, 768] float32."""
    rows = {(r["id"], r["version"]): int(r["row"]) for r in csv.DictReader(open(f"{acts}/index.csv"))}
    A = np.load(f"{acts}/L{layer:02d}.npy", mmap_mode="r")
    toks, scene, ver = [], [], []
    for si, rec in enumerate(meta):
        if len(far[si]) == 0:
            continue
        for v in ("S", "Sp"):
            h = np.asarray(A[rows[(rec["id"], v)]], dtype=np.float32)
            toks.append(h[far[si] + 1])           # +1: токен 0 — CLS
            scene.append(si); ver.append(v)
    return toks, np.array(scene), ver


def feats_mean(toks):
    return np.stack([t.mean(0) for t in toks])


def feats_quad(toks, scene, far):
    out = np.zeros((len(toks), 4, toks[0].shape[1]), dtype=np.float32)
    for i, (t, si) in enumerate(zip(toks, scene)):
        qd = np.array([quad_of(p) for p in far[si]])
        for k in range(4):
            if (qd == k).any():
                out[i, k] = t[qd == k].mean(0)
    return out.reshape(len(toks), -1)


def feats_grid(toks, scene, far, pca):
    out = np.zeros((len(toks), G * G, PCA_DIM), dtype=np.float32)
    for i, (t, si) in enumerate(zip(toks, scene)):
        out[i, far[si]] = pca.transform(t)
    return out.reshape(len(toks), -1)


def score(clf, X, yt, yr):
    d = clf.predict_proba(X)
    col = {c: i for i, c in enumerate(clf.classes_)}
    pick = lambda ys: np.array([d[k, col[c]] if c in col else -np.inf for k, c in enumerate(ys)])
    pt, pr = pick(yt), pick(yr)
    return np.where(pt > pr, 1.0, np.where(pt == pr, 0.5, 0.0))


def logreg(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def fit(C, X, y, warn):
    clf = logreg(C)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(X, y)
    warn[0] += sum(issubclass(x.category, ConvergenceWarning) for x in w)
    return clf


def run_layer(toks, scene, ver, far, labels, folds, n_sc, readouts, log, inner_cv=True):
    """Баллы по сценам: res[readout][query] = массив [n_sc] (NaN — сцена без дальнего фона)."""
    warn = [0]
    sc_img = {r: {q: np.full(len(toks), np.nan) for q in QUERIES} for r in readouts}
    chosen_C = {q: [] for q in QUERIES}
    y = {q: (np.array([labels[q][si][v][0] for si, v in zip(scene, ver)]),
             np.array([labels[q][si][v][1] for si, v in zip(scene, ver)])) for q in QUERIES}
    Xm = feats_mean(toks) if "R0" in readouts else None
    Xq = feats_quad(toks, scene, far) if "R2" in readouts else None
    rng = np.random.default_rng(0)
    for f in range(N_FOLDS):
        te = folds[scene] == f
        tr = ~te
        if "R1" in readouts:
            pool = np.concatenate([toks[i] for i in np.where(tr)[0]])
            sub = pool[rng.choice(len(pool), size=min(PCA_FIT_TOKENS, len(pool)), replace=False)]
            pca = PCA(n_components=PCA_DIM, random_state=0).fit(sub)
            log(f"      фолд {f}: PCA {PCA_DIM} компонент объясняет {pca.explained_variance_ratio_.sum() * 100:.1f}% дисперсии")
            Xg = feats_grid(toks, scene, far, pca)
        for q in QUERIES:
            yt, yr = y[q]
            if "R0" in readouts:
                sc_img["R0"][q][te] = score(fit(C_MAIN, Xm[tr], yt[tr], warn), Xm[te], yt[te], yr[te])
            if "R2" in readouts:
                sc_img["R2"][q][te] = score(fit(C_MAIN, Xq[tr], yt[tr], warn), Xq[te], yt[te], yr[te])
            if "R1" in readouts:
                # внутренняя 3-кратная проверка по сценам обучающей части: выбор C
                tr_idx = np.where(tr)[0]
                inner = folds[scene[tr_idx]]            # номера внешних фолдов обучающих сцен
                uniq = sorted(set(inner))
                grp = {u: i % INNER for i, u in enumerate(uniq)}
                ig = np.array([grp[u] for u in inner])
                best = None if inner_cv else (C_CHECK, float("nan"))
                for C in (C_GRID if inner_cv else []):
                    s = []
                    for k in range(INNER):
                        a, b = tr_idx[ig != k], tr_idx[ig == k]
                        s.append(score(fit(C, Xg[a], yt[a], warn), Xg[b], yt[b], yr[b]).mean())
                    if best is None or np.mean(s) > best[1] + 1e-12:
                        best = (C, float(np.mean(s)))
                chosen_C[q].append(best[0])
                sc_img["R1"][q][te] = score(fit(best[0], Xg[tr], yt[tr], warn), Xg[te], yt[te], yr[te])
    res = {}
    for r in readouts:
        res[r] = {}
        for q in QUERIES:
            s = sc_img[r][q]
            ps = np.bincount(scene, weights=s, minlength=n_sc) / np.maximum(np.bincount(scene, minlength=n_sc), 1)
            ps[np.bincount(scene, minlength=n_sc) == 0] = np.nan
            res[r][q] = ps
    return res, warn[0], chosen_C


def boot_mean(ps, idx):
    return float(np.nanmean(ps)), np.nanmean(ps[idx], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", nargs="+", default=["acts_v2", "acts_v2_rand0", "acts_v2_rand1", "acts_v2_rand2"],
                    help="первая папка — обученная сеть, остальные — случайные сети той же архитектуры")
    ap.add_argument("--tag", default="")
    ap.add_argument("--layers-desc", default=",".join(map(str, LAYERS_DESC)))
    args = ap.parse_args()
    stem = "probe_pos" + (f"_{args.tag}" if args.tag else "")
    desc = [int(x) for x in args.layers_desc.split(",") if x != ""]
    log = lambda s: print(s, flush=True)

    meta, colors, far, labels = load_scenes()
    n_sc = len(meta)
    folds = np.random.default_rng(0).permutation(n_sc) % N_FOLDS          # те же фолды, что в probe_v2
    nfar = np.array([len(f) for f in far])
    log(f"Сцен: {n_sc}; цветов {len(colors)}; дальний фон: в среднем {nfar.mean():.1f} патчей, пустой у {int((nfar == 0).sum())} сцен")
    log("Проверка 2 ✅ пиксели дальнего фона в S и Sp совпадают во всех сценах")
    log(f"R0 среднее (C={C_MAIN}); R1 сетка 14×14×PCA{PCA_DIM}, C из {C_GRID} внутренней {INNER}-кратной проверкой; "
        f"R2 четверти (C={C_MAIN}). {N_FOLDS} фолдов по сценам, бутстрэп {N_BOOT}.")

    boot_idx = np.random.default_rng(0).integers(0, n_sc, size=(N_BOOT, n_sc))
    cen = [(r["objects"][0]["center"], r["objects"][1]["center"]) for r in meta]
    same_row = np.array([abs(a[1] - b[1]) <= SAME for a, b in cen])      # для «левого»
    same_col = np.array([abs(a[0] - b[0]) <= SAME for a, b in cen])      # для «верхнего»
    sub = {"left": np.where(same_row)[0], "upper": np.where(same_col)[0]}
    sub_boot = {q: sub[q][np.random.default_rng(0).integers(0, len(sub[q]), size=(N_BOOT, len(sub[q])))] for q in QUERIES}
    log(f"Сцен с близнецами на одной высоте (|Δy| ≤ {SAME} px): {len(sub['left'])}; в одном столбце (|Δx| ≤ {SAME} px): {len(sub['upper'])}")
    rows_out, scores_npz, total_warn = [], {}, 0
    summary = {}
    for ai, acts in enumerate(args.acts):
        trained = ai == 0
        layers = sorted(set(LAYERS_ALL + (desc if trained else [])))
        log(f"\n### {acts}/  ({'обученная' if trained else 'случайная'})")
        for l in layers:
            t0 = time.time()
            toks, scene, ver = gather(acts, l, meta, far)
            ro = READOUTS if l in LAYERS_ALL else ["R0", "R2"]
            res, nw, chosen = run_layer(toks, scene, ver, far, labels, folds, n_sc, ro, log, inner_cv=(l != 0))
            total_warn += nw
            parts = []
            for r in ro:
                for q in QUERIES:
                    m, b = boot_mean(res[r][q], boot_idx)
                    lo, hi = np.percentile(b, [2.5, 97.5])
                    ms = float(np.nanmean(res[r][q][sub[q]]))
                    bs = np.nanmean(res[r][q][sub_boot[q]], axis=1)
                    los, his = np.percentile(bs, [2.5, 97.5])
                    rows_out.append([acts, f"L{l:02d}", r, q, f"{m:.5f}", f"{lo:.5f}", f"{hi:.5f}",
                                     f"{ms:.5f}", f"{los:.5f}", f"{his:.5f}",
                                     "/".join(map(str, chosen[q])) if r == "R1" else ""])
                    scores_npz[f"{acts}|L{l:02d}|{r}|{q}"] = res[r][q]
                    summary[(acts, l, r, q)] = res[r][q]
                parts.append(f"{r}: L {np.nanmean(res[r]['left']) * 100:5.1f}  U {np.nanmean(res[r]['upper']) * 100:5.1f}"
                             f" (подмн.: L {np.nanmean(res[r]['left'][sub['left']]) * 100:5.1f}  U {np.nanmean(res[r]['upper'][sub['upper']]) * 100:5.1f})")
            log(f"  L{l:02d}  " + "   ".join(parts) + f"   C(R1) left {chosen['left']} upper {chosen['upper']}"
                f"   предупр. {nw}   ({time.time() - t0:.0f} с)")
            if l == 0:   # проверка 1
                ok = all(abs(np.nanmean(res[r][q]) - 0.5) < 1e-12 for r in ro for q in QUERIES)
                log(f"  проверка 1 (L00 = ровно 50%): {'✅' if ok else '❌ ОШИБКА'}")
        with open(f"{stem}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["acts", "layer", "readout", "query", "acc", "ci_lo", "ci_hi", "acc_sub", "ci_lo_sub", "ci_hi_sub", "C_per_fold"])
            w.writerows(rows_out)
        np.savez_compressed(f"{stem}_scores.npz", **scores_npz)
    log(f"\nПроверка 4: предупреждений «обучение не сошлось»: {total_warn}")

    # проверка 3: R0 совпадает с probe_v2 (только если есть probe_v2*.csv для этой сети)
    try:
        ref = {}
        for fn, q in ((f"probe_v2{'_' + args.tag if args.tag else ''}.csv", "left"),
                      (f"probe_v2{'_' + args.tag + '_upper' if args.tag else '_upper'}.csv", "upper")):
            for r in csv.DictReader(open(fn)):
                if r["acts"] == args.acts[0] and r["probe"] == "logreg" and r["group"] == "far_bg" and r["layer"] == "L12":
                    ref[q] = float(r["acc"])
        for q in QUERIES:
            mine = float(np.nanmean(summary[(args.acts[0], 12, "R0", q)]))
            log(f"Проверка 3 ({q}): R0 {mine * 100:.2f} vs probe_v2 {ref[q] * 100:.2f} → "
                f"{'✅' if abs(mine - ref[q]) < 5e-4 else '❌ расхождение'}")
    except (FileNotFoundError, KeyError) as e:
        log(f"Проверка 3: не выполнена ({type(e).__name__}: {e})")

    # правило P1 (R1) и P2 (R2) на L12
    a0 = args.acts[0]
    rules = []
    for rule, R in (("P1", "R1"), ("R2-описательно", "R2")):
        sl, su = sub["left"], sub["upper"]
        L0, U0 = float(np.nanmean(summary[(a0, 12, "R0", "left")])), float(np.nanmean(summary[(a0, 12, "R0", "upper")]))
        L1, U1 = summary[(a0, 12, R, "left")][sl], summary[(a0, 12, R, "upper")][su]
        dL = L1 - L0
        dLm = float(np.nanmean(dL))
        dLb = np.nanmean(dL[np.random.default_rng(0).integers(0, len(sl), size=(N_BOOT, len(sl)))], axis=1)
        lo, hi = np.percentile(dLb, [2.5, 97.5])
        g0 = (U0 - L0) * 100
        g1 = (np.nanmean(U1) - np.nanmean(L1)) * 100
        log(f"  {R}: «левый» на подмножестве {np.nanmean(L1) * 100:.2f}%, «верхний» на подмножестве {np.nanmean(U1) * 100:.2f}%; "
            f"R0 по всем сценам: «левый» {L0 * 100:.2f}%, «верхний» {U0 * 100:.2f}%")
        rand_left = [float(np.nanmean(summary[(a, 12, R, "left")][sl])) * 100 for a in args.acts[1:]]
        valid = all(x <= 57.0 for x in rand_left)
        if rule != "P1":
            verdict = "(описательно; не правило — утечка через маску, см. ЛОВУШКА)"
        elif not valid:
            verdict = "не годится (случайные сети > 57%)"
        elif dLm * 100 >= M and lo > 0 and g1 <= 0.5 * g0:
            verdict = "сторона хранится в местах токенов"
        elif dLm * 100 >= M and lo > 0:
            verdict = "частично в местах"
        elif hi * 100 < M:
            verdict = "стёрта, не в местах"
        else:
            verdict = "не решено"
        log(f"Правило {rule} ({R} против R0, {a0}, L12; «левый» на {len(sl)} сценах с |Δy| ≤ {SAME} px, «верхний» на {len(su)} с |Δx| ≤ {SAME} px): ΔL = {dLm * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}] п.п.; "
            f"разрыв R0 {g0:.2f} → {R} {g1:.2f} п.п. (0,5·g0 = {0.5 * g0:.2f}); "
            f"«левый» {R} у случайных: {', '.join(f'{x:.1f}' for x in rand_left)} → «{verdict}»")
        rules.append([rule, R, a0, f"{dLm:.5f}", f"{lo:.5f}", f"{hi:.5f}", f"{g0:.3f}", f"{g1:.3f}",
                      ";".join(f"{x:.3f}" for x in rand_left), verdict])
    with open(f"{stem}_rules.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rule", "readout", "net", "dL", "dL_lo", "dL_hi", "gap_R0_pp", "gap_R_pp", "rand_left_pp", "verdict"])
        w.writerows(rules)
    log(f"\n→ {stem}.csv, {stem}_rules.csv, {stem}_scores.npz")


if __name__ == "__main__":
    main()
