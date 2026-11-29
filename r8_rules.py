"""
r8_rules.py — опыт R (условие 8: ViT-Tiny с нуля на ImageNet-100, все фото повёрнуты на 90° по часовой). Добавлено 21.11
(реестр 331–333; дизайн МОИ_ЗАМЕТКИ/ПЛАН_ОПЫТОВ_T_R.md; ставки Ерназара — реестр 332, до кода).

ЧТО ДЕЛАЕТ: читает зарегистрированные меры e_measure_full.py (md5 a5bd4b271cbf96936846484a54667a6b, без изменений) для
  условия 8, зёрна 0–3, и для условия 1 (ducms, те же зёрна), эпоха 40, дальний фон после финальной нормы; выносит вердикт по
  правилу R1, печатает справку и счёт ставок. Ничего не обучает и не меряет.

ПРАВИЛО R1 (из плана, без изменений):
  A: «левый» каждого зерна условия 8 выше каждого зерна условия 1, и разность средних > 3 п.п.;
  B: «верхний» каждого зерна условия 8 ниже каждого зерна условия 1, и разность средних > 3 п.п.
  A и B → «оси меняются»; только одно → «частично»; ни одного → «не подтверждено».
ГЕЙТ «выучил задачу»: top-1 на всех проверочных (повёрнутых) фото на эпохе 40 ≥ 20% у каждого из 4 зёрен условия 8
  (из логов обучения Kaggle). Если гейт не пройден хоть одним зерном — вердикт R1 «не определён».
ПРОВЕРКИ (все должны пройти, иначе вердикт печатается с пометкой ⚠ и в статью не идёт):
  R-a. Лог мер каждого зерна условия 8: md5 e_measure_full.py = a5bd4b27…, ни одного «⚠», все строки «Проверка N» с ✅.
  R-b. Строки случайных сетей (зёрна 100–102) в файлах условия 8 совпадают с файлами условия 1 (одинаковая мера).
  R-c. Числа условия 1 совпадают с зарегистрированными (Таблица 2 статьи): «левый» 51,8–53,4%, «верхний» 85,8–86,3% (±0,05).
  R-d. Лог обучения каждого зерна условия 8: md5 e_train_kaggle_r8.py = ожидаемому, GPU Tesla T4, точность float16,
       эпоха 40 закончена, сверка GPUAug ✅, условие 8 и нужное зерно.
СПРАВКА (не правило): чувствительность к зеркалу d(←→)/d(↑↓) (ratio) по зёрнам и среднее; q (на месте / перестановка)
  по обеим осям; CLS; top-1.
СТАВКИ (реестр 332): 332e среднее «левый» в [75; 88]%; 332f среднее «верхний» в [50; 56]%; 332g средняя ratio > 1;
  332h средняя ratio в [4; 7]; 332i R1 «оси меняются». Округление: 0,1 п.п. и 0,01.

ЗАПУСК (из папки binding-vit, после e_measure_full.py --cond 8 для зёрен 0–3):
  python r8_rules.py --logs ~/binding-vit-data/kaggle_r8 2>&1 | tee r8_rules_log.txt
  --selftest: проверка логики на синтетических числах (без файлов).
"""
import argparse
import csv
import os
import re

MEASURE_MD5 = "a5bd4b271cbf96936846484a54667a6b"
TRAIN_MD5 = "a3ddd14358437c0e33f878e33a733461"   # e_train_kaggle_r8.py, собранный make_r8.py из e_train_kaggle.py ducms
SEEDS = (0, 1, 2, 3)
C1_LEFT, C1_UPPER = (51.8, 53.4), (85.8, 86.3)


def ep40(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    e = [r for r in rows if r["point"] == "ep40"]
    assert len(e) == 1, f"{path}: нет строки ep40"
    rnd = [(r["seed"], r["ratio"], r["left"], r["upper"]) for r in rows if r["point"] == "random"]
    return e[0], rnd


def r1(L1, U1, L8, U8):
    m = lambda x: sum(x) / len(x)
    a = all(x > max(L1) for x in L8) and m(L8) - m(L1) > 3
    b = all(x < min(U1) for x in U8) and m(U1) - m(U8) > 3
    return a, b, ("оси меняются" if a and b else "частично" if a or b else "не подтверждено")


def check_measure_log(path):
    t = open(path, encoding="utf-8").read()
    md5_ok = f"md5 e_measure_full.py {MEASURE_MD5}" in t
    warn = t.count("⚠")
    checks = [l for l in t.splitlines() if re.match(r"\s*Проверка \d+", l)]
    bad = [l.strip()[:80] for l in checks if "✅" not in l]
    return md5_ok and warn == 0 and not bad and len(checks) > 0, f"md5 {'✅' if md5_ok else '⚠'}, «⚠» {warn}, строк проверок {len(checks)}, без ✅ {len(bad)}"


def train_log(path, seed):
    t = open(path, encoding="utf-8").read()
    top = re.findall(r"Эпоха 40 закончена:.*?top-1 на ВСЕХ проверочных фото ([\d.]+)%", t)
    ok = {
        "md5": f"md5 e_train_kaggle_r8.py {TRAIN_MD5}" in t,
        "T4": "Tesla T4" in t,
        "fp16": "float16 AMP" in t,
        "ep40": bool(top),
        "сверка": "СВЕРКА GPUAug с PIL-путём: наибольшая разница 0 уровней" in t or "наибольшая разница 1 уровней" in t,
        "усл/зерно": f"условие 8, seed {seed}" in t,
        "поворот": "RotCW(90° по часовой)" in t,
    }
    return (float(top[-1]) if top else None), ok


def verdict(L1, U1, L8, U8, R8, top1, checks_ok):
    a, b, v = r1(L1, U1, L8, U8)
    gate = all(t is not None and t >= 20 for t in top1)
    if not gate:
        v = "не определён (гейт top-1 ≥ 20% не пройден)"
    m = lambda x: sum(x) / len(x)
    mL, mU, mR = round(m(L8), 1), round(m(U8), 1), round(m(R8), 2)
    bets = {"332e": 75 <= mL <= 88, "332f": 50 <= mU <= 56, "332g": mR > 1, "332h": 4 <= mR <= 7, "332i": v == "оси меняются"}
    return a, b, v, gate, (mL, mU, mR), bets


def selftest():
    L1, U1 = [52.3, 51.8, 53.4, 51.9], [86.0, 85.8, 86.3, 86.0]
    cases = [
        ("оси меняются", [84.0, 85.1, 83.2, 86.0], [52.0, 51.5, 53.0, 52.4], [5.0, 6.2, 4.4, 5.5]),
        ("частично", [84.0, 85.1, 83.2, 86.0], [80.0, 86.5, 79.0, 78.0], [1.1, 0.9, 1.2, 1.0]),   # B: одно зерно не ниже
        ("частично", [53.0, 60.0, 61.0, 62.0], [52.0, 51.5, 53.0, 52.4], [2.0, 2.0, 2.0, 2.0]),   # A: одно зерно не выше
        ("не подтверждено", [52.0, 53.0, 52.5, 52.9], [85.0, 84.9, 85.5, 85.6], [0.2, 0.2, 0.2, 0.2]),  # разности < 3
    ]
    ok = True
    for want, L8, U8, R8 in cases:
        got = verdict(L1, U1, L8, U8, R8, [60, 61, 59, 60], True)[2]
        ok &= got == want
        print(f"  ждём «{want}» -> «{got}» {'✅' if got == want else '⚠️'}")
    got = verdict(L1, U1, *cases[0][1:], [60, 61, 15, 60], True)[2]
    ok &= got.startswith("не определён")
    print(f"  гейт: зерно с top-1 15% -> «{got}» {'✅' if got.startswith('не определён') else '⚠️'}")
    b = verdict(L1, U1, *cases[0][1:], [60] * 4, True)[5]
    ok &= all(b.values())
    print(f"  ставки на случае 1: {b} {'✅' if all(b.values()) else '⚠️'}")
    print("САМОПРОВЕРКА r8_rules:", "✅" if ok else "⚠️")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".", help="папка с e_measure_full_c{1,8}_s*.csv и их логами")
    ap.add_argument("--logs", default=os.path.expanduser("~/binding-vit-data/kaggle_r8"), help="логи обучения e_full_c8_s*_log.txt")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    P = lambda c, s, ext: os.path.join(args.dir, f"e_measure_full_c{c}_s{s}{ext}")
    E1 = {s: ep40(P(1, s, ".csv")) for s in SEEDS}
    E8 = {s: ep40(P(8, s, ".csv")) for s in SEEDS}
    f = lambda r, k, sc=100: sc * float(r[k])
    L1 = [f(E1[s][0], "left") for s in SEEDS]; U1 = [f(E1[s][0], "upper") for s in SEEDS]
    L8 = [f(E8[s][0], "left") for s in SEEDS]; U8 = [f(E8[s][0], "upper") for s in SEEDS]
    R8 = [f(E8[s][0], "ratio", 1) for s in SEEDS]; R1 = [f(E1[s][0], "ratio", 1) for s in SEEDS]
    allok = True
    print("=== Проверки")
    for s in SEEDS:
        ok, msg = check_measure_log(P(8, s, "_log.txt"))
        allok &= ok
        print(f"  R-a c8 s{s}: {msg}  {'✅' if ok else '⚠️'}")
    rb = all(E8[s][1] == E1[0][1] for s in SEEDS) and all(E1[s][1] == E1[0][1] for s in SEEDS)
    allok &= rb
    print(f"  R-b случайные сети одинаковы во всех файлах: {'✅' if rb else '⚠️'}")
    rc = (min(L1) >= C1_LEFT[0] - 0.05 and max(L1) <= C1_LEFT[1] + 0.05 and min(U1) >= C1_UPPER[0] - 0.05 and max(U1) <= C1_UPPER[1] + 0.05)
    allok &= rc
    print(f"  R-c условие 1: «левый» {[round(x, 2) for x in L1]}, «верхний» {[round(x, 2) for x in U1]} — как в Таблице 2: {'✅' if rc else '⚠️'}")
    top1 = []
    for s in SEEDS:
        p = os.path.join(args.logs, f"e_full_c8_s{s}_log.txt")
        t, ok = train_log(p, s) if os.path.exists(p) else (None, {"лог": False})
        top1.append(t)
        good = all(ok.values())
        allok &= good
        print(f"  R-d c8 s{s}: top-1 эп. 40 {t}%; {', '.join(k + (' ✅' if v else ' ⚠️') for k, v in ok.items())}")
    a, b, v, gate, (mL, mU, mR), bets = verdict(L1, U1, L8, U8, R8, top1, allok)
    print("\n=== Эпоха 40, дальний фон, после финальной нормы (в %, ratio = d(←→)/d(↑↓))")
    for s in SEEDS:
        r = E8[s][0]
        print(f"  c8 s{s}: «левый» {L8[s]:.2f} [{f(r,'left_lo'):.2f}; {f(r,'left_hi'):.2f}]  «верхний» {U8[s]:.2f} [{f(r,'upper_lo'):.2f}; {f(r,'upper_hi'):.2f}]  "
              f"разрыв {f(r,'gap'):.2f}  ratio {R8[s]:.3f} [{f(r,'ratio_lo',1):.3f}; {f(r,'ratio_hi',1):.3f}]  "
              f"q←→ {f(r,'q_lr',1):.3f}  q↑↓ {f(r,'q_ud',1):.3f}  CLS «левый» {f(r,'cls_left'):.2f} «верхний» {f(r,'cls_upper'):.2f}")
    m = lambda x: sum(x) / len(x)
    print(f"  среднее c8: «левый» {m(L8):.2f}, «верхний» {m(U8):.2f}, ratio {m(R8):.3f};  c1: «левый» {m(L1):.2f}, «верхний» {m(U1):.2f}, ratio {m(R1):.3f}")
    print(f"\nПРАВИЛО R1: A («левый» c8 > каждого c1 и +{m(L8) - m(L1):.2f} п.п.) {'да' if a else 'нет'}; "
          f"B («верхний» c8 < каждого c1 и −{m(U1) - m(U8):.2f} п.п.) {'да' if b else 'нет'}; гейт top-1 {'✅' if gate else '⚠️'}")
    print(f"ВЕРДИКТ R1: «{v}»" + ("" if allok else "   ⚠️ не все проверки прошли — в статью не идёт до разбора"))
    print(f"\nСТАВКИ ЕРНАЗАРА (реестр 332): среднее «левый» {mL}, «верхний» {mU}, ratio {mR}")
    names = {"332e": "«левый» в [75; 88]", "332f": "«верхний» в [50; 56]", "332g": "ratio > 1", "332h": "ratio в [4; 7]", "332i": "R1 «оси меняются»"}
    for k, ok in bets.items():
        print(f"  {k} {names[k]} -> {'✅ попал' if ok else '❌ мимо'}")
    print(f"  итого {sum(bets.values())} из 5")


if __name__ == "__main__":
    main()
