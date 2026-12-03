"""
pt_probe.py — опыт PT, шаг 2 из 2: пробы на сохранённой сетке токенов и правила вывода. Добавлено 3.12.2026.
Сетей не запускает: читает ~/binding-vit-data/pt/<сеть>/<набор>.npy (их пишет pt_extract.py).

ВОПРОС (рецензия эксперта на v5.2, п. 1–3): главные числа опыта с обучением ViT-Tiny (§4) получены по СРЕДНЕМУ
из токенов дальнего фона. Среднее не знает, где стоит токен, а у этих сетей отражение лево–право в основном
ПЕРЕСТАВЛЯЕТ токены (q = 0,12–0,19). Если дать пробе место каждого токена — вернётся ли «левый»?

НАБОРЫ СЦЕН:
  data_A_left — близнецы РОВНО на одной высоте; вопрос «левый» (высота не различает близнецов).
  data_A_up   — близнецы РОВНО на одной вертикали; вопрос «верхний».
  data_v2     — сцены статьи; только R0 и CLS (проверка 6: совпадение с числами статьи).
  Уровень случайности на дальнем фоне и «нетронутых» — РОВНО 50%: их пиксели в S и Sp одинаковы (проверка 2).

СЧИТЫВАТЕЛИ (последний слой; балл — как во всей работе: проба по 6 цветам ставит цвет близнеца-вопроса выше
цвета другого близнеца; 5 фолдов по сценам — те же, что везде: permutation(seed 0) % 5; бутстрэп 1000, seed 0):
  CLS — токен CLS (логрег C = 0,1).
  R0  — среднее по токенам дальнего фона (логрег C = 0,1) — как в статье.
  R1  — «сетка»: каждый токен дальнего фона → PCA 32 (PCA учится только на токенах обучающих сцен фолда) → на своё
        место в сетке G × G (G = 14 при патче 16, 16 при патче 14), пустые места — нули. Как в опыте P. Только у
        больших сетей (сравнение с P), описательно.
  R3  — ОСНОВНОЙ: «среднее ⊕ сетка» (R0 и R1 склеены). C — внутренней 3-кратной проверкой по сценам обучающей
        части из {0,001; 0,01; 0,1}. По построению видит всё, что видит R0.
  Контроли (описательно, C = 0,01 без внутренней проверки — время):
    TW0 / TW3 — среднее / среднее ⊕ сетка по токенам САМИХ близнецов (оба близнеца). Здесь сторона заведомо лежит
                в местах токенов (пиксели близнецов в S и Sp переставлены): TW3 должен читать обе оси ≈ 100%,
                TW0 — заметно ниже. Положительный контроль по осям (рецензия, п. 3).
    UN0 / UN3 — то же по «нетронутым» объектам (не участвуют в обмене; пиксели S и Sp одинаковы; у сцен
                из 2 объектов их нет). Считыватель (ii) статьи — теперь показан (рецензия, п. 3).

ПРАВИЛА ВЫВОДА (записываются в регистрацию ДО запуска; M = 10 п.п.):
  Для каждой сети (ViT-Tiny — среднее по 4 зёрнам на уровне сцен) на её наборе:
    ΔL = R3 − R0 («левый», data_A_left), 95% интервал — бутстрэп по сценам (одни и те же сцены, пары);
    g0 = U(R0) − L(R0), g1 = U(R3) − L(R3) (U — на data_A_up: другой набор сцен, бутстрэп независимо).
  PT1 (ViT-Tiny, каждое условие; главное — условие 1) и PT3 (DINO, CLIP):
    «сторона хранится в местах токенов» — ΔL ≥ M, нижняя граница > 0 и g1 ≤ 0,5·g0;
    «частично в местах»                 — ΔL ≥ M, нижняя граница > 0 и g1 > 0,5·g0;
    «малый прирост из мест (< M)»       — верхняя граница ΔL < M, нижняя > 0;
    «не в местах»                       — верхняя граница ΔL < M, нижняя ≤ 0;
    к каждому вердикту — уточнение по L(R3): «не читается» (верхняя граница < 55%), «читается» (нижняя > 55%),
    иначе «на грани 55%»;
    иначе «не решено».
    Годность: L(R3) и U(R3) у каждой случайной сети той же архитектуры ≤ 57%; иначе «не годится».
  PT2 (ViT-Tiny, контрасты §4 по R3; разности средних по 4 зёрнам):
    (i)   c1 − c3, «верхний» (вертикальные отражения убирают «верхний»), пары по сценам;
    (ii)  c6 − c7, «левый» (упорядоченная пара сохраняет «левый»), пары по сценам;
    (iii) c8: L − U (поворот меняет оси), разные наборы — бутстрэп независимо;
    (iv)  c1: U − L (исходный разрыв), разные наборы.
    «сохраняется» — разность ≥ M и нижняя граница > 0; «ослабевает» — нижняя граница > 0, разность < M;
    «исчезает» — нижняя граница ≤ 0.
  PT4 (DINOv2-B/14 с регистрами − без, «левый», R3, пары по сценам) — описательно (и ставка 387d).

ВСТРОЕННЫЕ ПРОВЕРКИ:
  1. L00 (сети с сохранённым L00): токены дальнего фона в S и Sp совпадают до бита; R0 и R3 = РОВНО 50,0%.
  2. Пиксели дальнего фона и «нетронутых» в S и Sp совпадают (probe_big.scene_groups, каждая сцена).
  4. Число предупреждений «обучение не сошлось» печатается.
  5. Доля дисперсии PCA печатается (минимум по фолдам).
  6. data_v2: R0 и CLS ViT-Tiny (24 обученные, эпоха 40, и 3 случайные) совпадают с e_measure_full*.csv до 0,5 п.п.
  8. TW3 ≥ 90% по обеим осям у всех обученных сетей (проба умеет читать обе оси, когда сторона — в местах).
  9. Группы и ответы: в data_A_left у близнецов одна высота, в data_A_up — одна вертикаль (каждая сцена).

ЗАПУСК (из папки binding-vit, после pt_extract.py):
  caffeinate -i python pt_probe.py --jobs 4 2>&1 | tee pt_probe_log.txt
  → pt_probe.csv (все числа), pt_rules.csv (правила), pt_scores/<сеть>__<набор>.npz (баллы по сценам).
  Готовые пары «сеть × набор» пропускаются. Только сводка: python pt_probe.py --summary
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")        # до numpy: процессы не дерутся за ядра
import argparse
import csv
import glob
import json
import time
import warnings

import numpy as np

QUERIES = ("left", "upper")
N_FOLDS, N_BOOT, INNER = 5, 1000, 3
C_MAIN, C_FIX = 0.1, 0.01
C_GRID = (0.001, 0.01, 0.1)
PCA_DIM, PCA_FIT_TOKENS = 32, 60000
M = 10.0
VALID_MAX = 57.0
SET_QUERY = {"data_A_left": ("left",), "data_A_up": ("upper",), "data_v2": ("left", "upper")}
PT_DIR = os.path.expanduser("~/binding-vit-data/pt")
SCORES = "pt_scores"
CONDS = (1, 2, 3, 6, 7, 8)


# ------------------------------------------------------------------ сцены и группы
_GROUPS = {}


def scene_groups(data, P):
    """Группы патчей (номера 0..G²−1) и ответы для каждой сцены набора; проверки 2 и 9."""
    key = (data, P)
    if key in _GROUPS:
        return _GROUPS[key]
    import probe_big as pb
    G = 224 // P
    pb.DATA, pb.FAR = data, (3 if P == 16 else 4)       # дальний фон: зазор ≥ 32 px (как в статье и many_nets.py)
    meta = [json.loads(line) for line in open(f"{data}/meta.jsonl")]
    colors = sorted({o[k] for r in meta for o in r["objects"] for k in ("color", "color_Sp")})
    out = []
    for r in meta:
        g, ans = pb.scene_groups(r, colors, p=P, g=G, check_pixels=True)     # проверка 2 внутри
        c0, c1 = r["objects"][0]["center"], r["objects"][1]["center"]
        if data == "data_A_left":
            assert c0[1] == c1[1] and c0[0] != c1[0], f"{r['id']}: близнецы не на одной высоте"
        if data == "data_A_up":
            assert c0[0] == c1[0] and c0[1] != c1[1], f"{r['id']}: близнецы не на одной вертикали"
        twins = np.union1d(g["twin0"], g["twin1"])
        out.append(dict(far=np.asarray(g["far_bg"], int), twin=np.asarray(twins, int), un=np.asarray(g["unchanged"], int),
                        t0=np.asarray(g["twin0"], int), t1=np.asarray(g["twin1"], int),
                        ans={q: ans[q][1] for q in QUERIES}))
    _GROUPS[key] = (meta, colors, out, G)
    return _GROUPS[key]


# ------------------------------------------------------------------ пробы
def logreg(C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def fit(C, X, y, warn):
    from sklearn.exceptions import ConvergenceWarning
    clf = logreg(C)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(X, y)
    warn[0] += sum(issubclass(x.category, ConvergenceWarning) for x in w)
    return clf


def score(clf, X, yt, yr):
    d = clf.predict_proba(X)
    col = {c: i for i, c in enumerate(clf.classes_)}
    pick = lambda ys: np.array([d[k, col[c]] if c in col else -np.inf for k, c in enumerate(ys)])
    pt, pr = pick(yt), pick(yr)
    return np.where(pt > pr, 1.0, np.where(pt == pr, 0.5, 0.0))


def tokens(A, groups, key, n_pre):
    """Список токенов группы для каждой картинки (сцена, S/Sp) — только сцены, где группа не пуста."""
    toks, scene, ver = [], [], []
    for si, g in enumerate(groups):
        idx = g[key]
        if len(idx) == 0:
            continue
        for vi in range(2):
            toks.append(np.asarray(A[si, vi, n_pre + idx], dtype=np.float32))
            scene.append(si); ver.append(vi)
    return toks, np.array(scene), np.array(ver)


def grid_feats(toks, scene, groups, key, pca, G):
    out = np.zeros((len(toks), G * G, PCA_DIM), dtype=np.float32)
    for i, (t, si) in enumerate(zip(toks, scene)):
        out[i, groups[si][key]] = pca.transform(t)
    return out.reshape(len(toks), -1)


def per_scene(s, scene, n_sc):
    cnt = np.bincount(scene, minlength=n_sc)
    ps = np.bincount(scene, weights=s, minlength=n_sc) / np.maximum(cnt, 1)
    ps[cnt == 0] = np.nan
    return ps


def run_group(toks, scene, ver, groups, key, q, folds, n_sc, G, readers, inner_cv, warn, log, tag):
    """Баллы по сценам для считывателей из readers ⊂ {mean, grid, both}."""
    from sklearn.decomposition import PCA
    yt = np.array([groups[si]["ans"][q][("S", "Sp")[v]][0] for si, v in zip(scene, ver)])
    yr = np.array([groups[si]["ans"][q][("S", "Sp")[v]][1] for si, v in zip(scene, ver)])
    Xm = np.stack([t.mean(0) for t in toks])
    out = {r: np.full(len(toks), np.nan) for r in readers}
    chosen = {r: [] for r in readers}
    rng = np.random.default_rng(0)
    evr = []
    for f in range(N_FOLDS):
        te = folds[scene] == f
        tr = ~te
        if "mean" in readers:
            out["mean"][te] = score(fit(C_MAIN, Xm[tr], yt[tr], warn), Xm[te], yt[te], yr[te])
        if not ({"grid", "both"} & set(readers)):
            continue
        pool = np.concatenate([toks[i] for i in np.where(tr)[0]])
        sub = pool[rng.choice(len(pool), size=min(PCA_FIT_TOKENS, len(pool)), replace=False)]
        pca = PCA(n_components=PCA_DIM, random_state=0).fit(sub)
        evr.append(float(pca.explained_variance_ratio_.sum()))
        Xg = grid_feats(toks, scene, groups, key, pca, G)
        feats = {"grid": Xg, "both": np.concatenate([Xm, Xg], 1)}
        for r in ("grid", "both"):
            if r not in readers:
                continue
            X = feats[r]
            tr_idx = np.where(tr)[0]
            if inner_cv:
                outer = folds[scene[tr_idx]]
                grp = {u: i % INNER for i, u in enumerate(sorted(set(outer)))}
                ig = np.array([grp[u] for u in outer])
                best = None
                for C in C_GRID:
                    s = [score(fit(C, X[tr_idx[ig != k]], yt[tr_idx[ig != k]], warn), X[tr_idx[ig == k]],
                               yt[tr_idx[ig == k]], yr[tr_idx[ig == k]]).mean() for k in range(INNER)]
                    if best is None or np.mean(s) > best[1] + 1e-12:
                        best = (C, float(np.mean(s)))
                C = best[0]
            else:
                C = C_FIX
            chosen[r].append(C)
            out[r][te] = score(fit(C, X[tr], yt[tr], warn), X[te], yt[te], yr[te])
    res = {r: per_scene(out[r], scene, n_sc) for r in readers}
    return res, chosen, (min(evr) if evr else float("nan"))


def job(tag, data):
    """Одна сеть × один набор → pt_scores/<tag>__<data>.npz и строка лога."""
    t0 = time.time()
    info = json.load(open(os.path.join(PT_DIR, tag, "info.json")))
    P = info["patch"]
    n_pre = info["sets"][data]["n_pre"]
    meta, colors, groups, G = scene_groups(data, P)
    n_sc = len(meta)
    folds = np.random.default_rng(0).permutation(n_sc) % N_FOLDS
    A = np.load(os.path.join(PT_DIR, tag, f"{data}.npy"), mmap_mode="r")
    assert A.shape[0] == n_sc and A.shape[2] == n_pre + G * G, f"{tag}/{data}: форма {A.shape}"
    big = not tag.startswith("tiny")
    warn, res, lines, extra = [0], {}, [], {}
    for q in SET_QUERY[data]:
        Xc = np.asarray(A[:, :, 0], dtype=np.float32)                       # CLS
        yt = np.array([[g["ans"][q][v][0] for v in ("S", "Sp")] for g in groups])
        yr = np.array([[g["ans"][q][v][1] for v in ("S", "Sp")] for g in groups])
        sc = np.repeat(np.arange(n_sc), 2)
        s = np.zeros(2 * n_sc)
        for f in range(N_FOLDS):
            te = folds[sc] == f
            X = Xc.reshape(2 * n_sc, -1)
            s[te] = score(fit(C_MAIN, X[~te], yt.reshape(-1)[~te], warn), X[te], yt.reshape(-1)[te], yr.reshape(-1)[te])
        res[f"CLS|{q}"] = per_scene(s, sc, n_sc)
        toks, scene, ver = tokens(A, groups, "far", n_pre)
        if data == "data_v2":
            r, _, _ = run_group(toks, scene, ver, groups, "far", q, folds, n_sc, G, ("mean",), False, warn, None, tag)
            res[f"R0|{q}"] = r["mean"]
            continue
        rd = ("mean", "grid", "both") if big else ("mean", "both")
        r, ch, evr = run_group(toks, scene, ver, groups, "far", q, folds, n_sc, G, rd, True, warn, None, tag)
        res[f"R0|{q}"], res[f"R3|{q}"] = r["mean"], r["both"]
        extra[f"C_R3|{q}"] = ch["both"]
        if big:
            res[f"R1|{q}"] = r["grid"]
            extra[f"C_R1|{q}"] = ch["grid"]
        extra[f"evr_far|{q}"] = evr
        for key, nm in (("twin", "TW"), ("un", "UN")):
            tk, scn, vr = tokens(A, groups, key, n_pre)
            r, _, ev = run_group(tk, scn, vr, groups, key, q, folds, n_sc, G, ("mean", "both"), False, warn, None, tag)
            res[f"{nm}0|{q}"], res[f"{nm}3|{q}"] = r["mean"], r["both"]
        # проверка 1 (L00)
        l00 = os.path.join(PT_DIR, tag, f"{data}_L00.npy")
        if os.path.exists(l00):
            B = np.load(l00, mmap_mode="r")
            same = all(np.array_equal(np.asarray(B[si, 0, n_pre + g["far"]]), np.asarray(B[si, 1, n_pre + g["far"]]))
                       for si, g in enumerate(groups))
            tk, scn, vr = tokens(B, groups, "far", n_pre)
            r, _, _ = run_group(tk, scn, vr, groups, "far", q, folds, n_sc, G, ("mean", "both"), False, warn, None, tag)
            exact = all(abs(np.nanmean(r[k]) - 0.5) < 1e-12 for k in ("mean", "both"))
            extra[f"check1|{q}"] = bool(same and exact)
            extra[f"check1_vals|{q}"] = [float(np.nanmean(r["mean"])), float(np.nanmean(r["both"]))]
    os.makedirs(SCORES, exist_ok=True)
    np.savez_compressed(os.path.join(SCORES, f"{tag}__{data}.npz"), **res)
    extra.update(warn=warn[0], seconds=round(time.time() - t0, 1))
    json.dump(extra, open(os.path.join(SCORES, f"{tag}__{data}.json"), "w"))
    parts = "  ".join(f"{k} {np.nanmean(v) * 100:.1f}" for k, v in res.items())
    return f"  {tag} × {data}: {parts}   предупр. {warn[0]}  ({extra['seconds']} с)"


# ------------------------------------------------------------------ сводка и правила
def load_scores(tag, data):
    p = os.path.join(SCORES, f"{tag}__{data}.npz")
    return dict(np.load(p)) if os.path.exists(p) else None


def boot(ps, n=N_BOOT, seed=0):
    ok = ~np.isnan(ps)
    ps = ps[ok]
    idx = np.random.default_rng(seed).integers(0, len(ps), size=(n, len(ps)))
    b = ps[idx].mean(1)
    return float(ps.mean()) * 100, float(np.percentile(b, 2.5)) * 100, float(np.percentile(b, 97.5)) * 100


def boot_indep(a, b, n=N_BOOT, seed=0):
    """Разность средних двух РАЗНЫХ наборов сцен (a − b), бутстрэп независимо."""
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    rng = np.random.default_rng(seed)
    ba = a[rng.integers(0, len(a), size=(n, len(a)))].mean(1)
    bb = b[rng.integers(0, len(b), size=(n, len(b)))].mean(1)
    d = ba - bb
    return float(a.mean() - b.mean()) * 100, float(np.percentile(d, 2.5)) * 100, float(np.percentile(d, 97.5)) * 100


def avg(tags, data, key):
    """Среднее по сетям (зёрнам) на уровне сцен."""
    arrs = [load_scores(t, data)[key] for t in tags]
    return np.nanmean(np.stack(arrs), 0) if len(arrs) > 1 else arrs[0]


def verdict_pt1(dL, g0, g1, L3, valid):
    if not valid:
        return "не годится (случайные сети > 57%)"
    m, lo, hi = dL
    read = ("«левый» не читается" if L3[2] < 55.0 else ("«левый» читается" if L3[1] > 55.0 else "«левый» на грани 55%"))
    if m >= M and lo > 0:
        return ("сторона хранится в местах токенов" if g1 <= 0.5 * g0 else "частично в местах") + f"; {read}"
    if hi < M:
        return ("малый прирост из мест (< M)" if lo > 0 else "не в местах") + f"; {read}"
    return "не решено"


def verdict_pt2(d):
    m, lo, hi = d
    if m >= M and lo > 0:
        return "сохраняется"
    if lo > 0:
        return "ослабевает"
    return "исчезает"


def summary(log):
    rows, rules = [], []
    tags = sorted({os.path.basename(p).split("__")[0] for p in glob.glob(os.path.join(SCORES, "*.npz"))})
    log("\n================ СВОДКА ================")
    # все числа
    for t in tags:
        for data in ("data_v2", "data_A_left", "data_A_up"):
            s = load_scores(t, data)
            if s is None:
                continue
            for k, v in s.items():
                m, lo, hi = boot(v)
                rows.append([t, data, k.split("|")[0], k.split("|")[1], f"{m:.3f}", f"{lo:.3f}", f"{hi:.3f}", int((~np.isnan(v)).sum())])
    with open("pt_probe.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["net", "set", "reader", "query", "acc_pp", "ci_lo", "ci_hi", "n_scenes"])
        w.writerows(rows)
    # проверки 1, 4, 5, 8
    ok = {"1": True, "8": True}
    nwarn, evr_min = 0, 1.0
    for p in glob.glob(os.path.join(SCORES, "*.json")):
        e = json.load(open(p))
        nwarn += e["warn"]
        for k, v in e.items():
            if k.startswith("check1|"):
                ok["1"] &= v
            if k.startswith("evr_far"):
                evr_min = min(evr_min, v)
    for t in tags:
        if "rand" in t:
            continue
        for data, q in (("data_A_left", "left"), ("data_A_up", "upper")):
            s = load_scores(t, data)
            if s is not None and f"TW3|{q}" in s:
                ok["8"] &= np.nanmean(s[f"TW3|{q}"]) * 100 >= 90.0
    log(f"Проверка 1 (L00 = ровно 50%, токены дальнего фона S = Sp до бита): {'✅' if ok['1'] else '❌'}")
    log(f"Проверка 4: предупреждений «обучение не сошлось»: {nwarn};  проверка 5: PCA 32 объясняет не меньше {evr_min * 100:.1f}% дисперсии")
    log(f"Проверка 8 (TW3 ≥ 90% по обеим осям у обученных сетей): {'✅' if ok['8'] else '❌'}")
    # проверка 6
    try:
        bad = []
        for c in CONDS:
            for sd in range(4):
                fn = f"e_measure_full{'_c67' if c in (6, 7) else ''}_c{c}_s{sd}.csv"
                ref = [r for r in csv.DictReader(open(fn)) if r["epoch"] == "40"][0]
                s = load_scores(f"tiny_c{c}_s{sd}", "data_v2")
                for mine_k, ref_k in (("R0|left", "left"), ("R0|upper", "upper"), ("CLS|left", "cls_left"), ("CLS|upper", "cls_upper")):
                    d = abs(np.nanmean(s[mine_k]) - float(ref[ref_k])) * 100
                    if d > 0.5:
                        bad.append(f"c{c}_s{sd} {mine_k}: {np.nanmean(s[mine_k]) * 100:.2f} vs {float(ref[ref_k]) * 100:.2f}")
        for rs in (100, 101, 102):                       # случайные ViT-Tiny: строки «random» того же файла
            ref = [r for r in csv.DictReader(open("e_measure_full_c1_s0.csv")) if r["point"] == "random" and r["seed"] == str(rs)][0]
            s = load_scores(f"tiny_rand{rs}", "data_v2")
            for mine_k, ref_k in (("R0|left", "left"), ("R0|upper", "upper"), ("CLS|left", "cls_left"), ("CLS|upper", "cls_upper")):
                d = abs(np.nanmean(s[mine_k]) - float(ref[ref_k])) * 100
                if d > 0.5:
                    bad.append(f"rand{rs} {mine_k}: {np.nanmean(s[mine_k]) * 100:.2f} vs {float(ref[ref_k]) * 100:.2f}")
        log(f"Проверка 6 (data_v2: R0 и CLS = e_measure_full*.csv, эпоха 40 и случайные, ±0,5 п.п.): " + ("✅" if not bad else "❌ " + "; ".join(bad)))
    except (FileNotFoundError, TypeError, IndexError) as e:
        log(f"Проверка 6: не выполнена ({type(e).__name__}: {e})")

    def pt1(name, tags_net, tags_rand):
        L0, L3 = avg(tags_net, "data_A_left", "R0|left"), avg(tags_net, "data_A_left", "R3|left")
        U0, U3 = avg(tags_net, "data_A_up", "R0|upper"), avg(tags_net, "data_A_up", "R3|upper")
        dL = boot(L3 - L0)
        g0, g1 = (np.nanmean(U0) - np.nanmean(L0)) * 100, (np.nanmean(U3) - np.nanmean(L3)) * 100
        rand = [(np.nanmean(load_scores(t, "data_A_left")["R3|left"]) * 100, np.nanmean(load_scores(t, "data_A_up")["R3|upper"]) * 100)
                for t in tags_rand]
        valid = all(max(a, b) <= VALID_MAX for a, b in rand)
        v = verdict_pt1(dL, g0, g1, boot(L3), valid)
        log(f"  {name}: L(R0) {boot(L0)[0]:.1f}  L(R3) {boot(L3)[0]:.1f} [{boot(L3)[1]:.1f}; {boot(L3)[2]:.1f}]  "
            f"ΔL {dL[0]:+.2f} [{dL[1]:+.2f}; {dL[2]:+.2f}]  U(R0) {boot(U0)[0]:.1f}  U(R3) {boot(U3)[0]:.1f}  "
            f"g0 {g0:.1f} → g1 {g1:.1f}  случайные L/U(R3): {', '.join(f'{a:.1f}/{b:.1f}' for a, b in rand)}  → «{v}»")
        desc = []
        for k, d, q in (("CLS", "data_A_left", "left"), ("CLS", "data_A_up", "upper"), ("TW0", "data_A_left", "left"), ("TW3", "data_A_left", "left"),
                        ("TW3", "data_A_up", "upper"), ("UN0", "data_A_left", "left"), ("UN3", "data_A_left", "left"), ("UN3", "data_A_up", "upper")):
            try:
                desc.append(f"{k} {'L' if q == 'left' else 'U'} {np.nanmean(avg(tags_net, d, f'{k}|{q}')) * 100:.1f}")
            except KeyError:
                pass
        if desc:
            log("      описательно: " + "  ".join(desc))
        rules.append(["PT1/PT3", name, "dL", f"{dL[0]:.3f}", f"{dL[1]:.3f}", f"{dL[2]:.3f}",
                      f"L0={boot(L0)[0]:.3f};L3={boot(L3)[0]:.3f};U0={boot(U0)[0]:.3f};U3={boot(U3)[0]:.3f};g0={g0:.3f};g1={g1:.3f};"
                      f"rand={';'.join(f'{a:.2f}/{b:.2f}' for a, b in rand)}", v])
        return L3, U3

    tiny_rand = [f"tiny_rand{r}" for r in (100, 101, 102)]
    have = lambda ts: all(load_scores(t, d) is not None for t in ts for d in ("data_A_left", "data_A_up"))
    log("\nПравило PT1 (ViT-Tiny, среднее по 4 зёрнам, M = 10 п.п.):")
    L3c, U3c = {}, {}
    for c in CONDS:
        ts = [f"tiny_c{c}_s{s}" for s in range(4)]
        if have(ts + tiny_rand):
            L3c[c], U3c[c] = pt1(f"ViT-Tiny условие {c}", ts, tiny_rand)
    if len(L3c) == len(CONDS):
        log("\nПравило PT2 (контрасты §4 по R3):")
        for nm, d in (("(i) c1 − c3, «верхний» (пары)", boot(U3c[1] - U3c[3])),
                      ("(ii) c6 − c7, «левый» (пары)", boot(L3c[6] - L3c[7])),
                      ("(iii) c8: L − U (разные наборы)", boot_indep(L3c[8], U3c[8])),
                      ("(iv) c1: U − L (разные наборы)", boot_indep(U3c[1], L3c[1]))):
            v = verdict_pt2(d)
            log(f"  {nm}: {d[0]:+.2f} [{d[1]:+.2f}; {d[2]:+.2f}] → «{v}»")
            rules.append(["PT2", nm, "diff", f"{d[0]:.3f}", f"{d[1]:.3f}", f"{d[2]:.3f}", "", v])
    log("\nПравило PT3 (большие сети, M = 10 п.п.):")
    for name, t, r in (("DINO ViT-B/16", "dino_b", "dino_b_rand0"), ("CLIP ViT-B/16", "clip_b", "clip_b_rand0"),
                       ("DINOv2-B/14", "dinov2_b", "dinov2_b_rand0"), ("DINOv2-reg-B/14", "dinov2reg_b", "dinov2reg_b_rand0")):
        if have([t, r]):
            pt1(name, [t], [r])
            s = load_scores(t, "data_A_left")
            log(f"      R1 (только сетка, как в P): «левый» {np.nanmean(s['R1|left']) * 100:.1f}")
    if have(["dinov2_b", "dinov2reg_b"]):
        d = boot(load_scores("dinov2reg_b", "data_A_left")["R3|left"] - load_scores("dinov2_b", "data_A_left")["R3|left"])
        log(f"\nPT4 (описательно): DINOv2 с регистрами − без, «левый» R3: {d[0]:+.2f} [{d[1]:+.2f}; {d[2]:+.2f}]")
        rules.append(["PT4", "DINOv2 reg − noreg", "diff L(R3)", f"{d[0]:.3f}", f"{d[1]:.3f}", f"{d[2]:.3f}", "", "описательно"])
    with open("pt_rules.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rule", "what", "stat", "value_pp", "ci_lo", "ci_hi", "parts", "verdict"])
        w.writerows(rules)
    log("\n→ pt_probe.csv, pt_rules.csv, pt_scores/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--only", default="", help="через запятую: теги сетей (для проверки)")
    args = ap.parse_args()
    log = lambda s: print(s, flush=True)
    log(f"=== PT, пробы   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    if not args.summary:
        todo = []
        only = set(x for x in args.only.split(",") if x)
        for p in sorted(glob.glob(os.path.join(PT_DIR, "*", "info.json"))):
            info = json.load(open(p))
            if only and info["tag"] not in only:
                continue
            for d in info["sets"]:
                if not os.path.exists(os.path.join(SCORES, f"{info['tag']}__{d}.npz")):
                    todo.append((info["tag"], d))
        log(f"Пар «сеть × набор» к расчёту: {len(todo)} (процессов {args.jobs})")
        for d, P in {(d, json.load(open(os.path.join(PT_DIR, t, 'info.json')))['patch']) for t, d in todo}:
            scene_groups(d, P)                       # проверки 2 и 9 — до параллельной части
            log(f"  группы {d} (патч {P}): проверки 2 и 9 ✅")
        if args.jobs > 1:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(args.jobs) as ex:
                futs = [ex.submit(job, t, d) for t, d in todo]
                for f in as_completed(futs):
                    log(f.result())
        else:
            for t, d in todo:
                log(job(t, d))
    summary(log)


if __name__ == "__main__":
    main()
