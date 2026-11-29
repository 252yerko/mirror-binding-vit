# Правило H3′ регистрации osf.io/pxaz4 (коллажи v3), дословно по тексту «Rule H3′»; ставки 304a–c, 304e, 304f (реестр 304).
# Написан 29.11.2026 после регистрации: только считает зарегистрированное правило по CSV зарегистрированной меры
# e_measure_full_c67.py (cf5aa24c…); не меняет ни меру, ни правило. Запуск из binding-vit:  python3 h3p_rules.py [--test]
import csv, os, sys, statistics as st
GATE = {"c6_s0 r": 55.92, "c7_s0 r": 45.33}   # гейт на зерне 0, эпоха 40 (реестр 308); порог 20%
SEEDS = (0, 1, 2, 3)
READOUTS = {"far background": ("left", "upper"), "CLS": ("cls_left", "cls_upper")}

def load(c, s):
    f = f"e_measure_full_c67_c{c}_s{s}.csv"
    if not os.path.exists(f): return None
    rows = [r for r in csv.DictReader(open(f)) if r["epoch"] == "40"]
    return rows[0] if rows else None

def rule(data, gate_ok):
    """data[(c, s)] = {'left':%, 'upper':%, 'cls_left':%, 'cls_upper':%} или None."""
    missing = [k for k in [(c, s) for c in (6, 7) for s in SEEDS] if data.get(k) is None]
    out = {}
    for name, (L, U) in READOUTS.items():
        l6 = [data[(6, s)][L] for s in SEEDS if data.get((6, s))]; l7 = [data[(7, s)][L] for s in SEEDS if data.get((7, s))]
        u6 = [data[(6, s)][U] for s in SEEDS if data.get((6, s))]; u7 = [data[(7, s)][U] for s in SEEDS if data.get((7, s))]
        dl = st.mean(l6) - st.mean(l7); du = st.mean(u6) - st.mean(u7)
        each = min(l6) > max(l7)
        conf = each and dl > 3 and dl > du
        out[name] = dict(each=each, dl=dl, du=du, conf=conf, conf_abs=each and dl > 3 and dl > abs(du), n6=len(l6), n7=len(l7))
    if missing or not gate_ok:
        verdict = "не оценено (not evaluated)"
    else:
        verdict = "подтверждено (confirmed)" if any(v["conf"] for v in out.values()) else "не показано (not shown)"
    return verdict, out, missing

def bets(verdict, out, data):
    full = verdict.startswith("подтверждено") or verdict.startswith("не показано")
    m6 = st.mean(data[(6, s)]["left"] for s in SEEDS if data.get((6, s)))
    m7 = st.mean(data[(7, s)]["left"] for s in SEEDS if data.get((7, s)))
    b = {"304a H3′ overall = confirmed": verdict.startswith("подтверждено") if full else None,
         "304b H3′ CLS = confirmed": out["CLS"]["conf"] if full else None,
         "304c H3′ far background = confirmed": out["far background"]["conf"] if full else None,
         "304e c6 «левый» (дальний фон, среднее) в [65; 85]": (65 <= round(m6, 1) <= 85) if full else None,
         "304f c7 «левый» (дальний фон, среднее) в [50; 55]": (50 <= round(m7, 1) <= 55) if full else None}
    return b, m6, m7

def report(data, gate_ok):
    verdict, out, missing = rule(data, gate_ok)
    for (c, s), v in sorted(data.items()):
        if v: print(f"  c{c}_s{s}: «левый» {v['left']:.2f}  «верхний» {v['upper']:.2f}  CLS «левый» {v['cls_left']:.2f}  CLS «верхний» {v['cls_upper']:.2f}")
    for name, v in out.items():
        print(f"  {name}: зёрен c6/c7 {v['n6']}/{v['n7']}; каждое c6 > каждого c7: {'да' if v['each'] else 'нет'}; "
              f"разность средних «левый» {v['dl']:+.2f} п.п. (> 3: {'да' if v['dl'] > 3 else 'нет'}); «верхний» {v['du']:+.2f}; "
              f"по тексту (> разности «верхнего»): {'да' if v['conf'] else 'нет'}; при чтении |разность «верхнего»|: {'да' if v['conf_abs'] else 'нет'}")
    if missing: print("  нет обучений (эпоха 40):", ", ".join(f"c{c}_s{s}" for c, s in missing))
    print("ВЕРДИКТ H3′:", verdict)
    b, m6, m7 = bets(verdict, out, data)
    print(f"СТАВКИ (реестр 304): среднее «левый» c6 {m6:.2f}, c7 {m7:.2f}")
    for k, v in b.items(): print(f"  {k} -> {'ждёт' if v is None else ('✅ попал' if v else '❌ мимо')}")
    return verdict, out, b

def fake(l6, l7, u6, u7, cl6=None, cl7=None, cu6=None, cu7=None):
    cl6, cl7, cu6, cu7 = cl6 or l6, cl7 or l7, cu6 or u6, cu7 or u7
    d = {}
    for i, s in enumerate(SEEDS):
        d[(6, s)] = dict(left=l6[i], upper=u6[i], cls_left=cl6[i], cls_upper=cu6[i])
        d[(7, s)] = dict(left=l7[i], upper=u7[i], cls_left=cl7[i], cls_upper=cu7[i])
    return d

if "--test" in sys.argv:
    T = [("подтверждено", fake([80]*4, [51]*4, [78]*4, [80]*4), True),
         ("не показано: перекрытие зёрен", fake([80, 80, 80, 50], [51, 51, 51, 52], [78]*4, [80]*4), True),
         ("не показано: разность ≤ 3", fake([54]*4, [51.5]*4, [78]*4, [80]*4), True),
         ("не показано: общее улучшение", fake([60]*4, [51]*4, [90]*4, [70]*4), True),
         ("подтверждено только по CLS", fake([52]*4, [51]*4, [78]*4, [80]*4, cl6=[80]*4, cl7=[51]*4), True),
         ("не оценено: нет зерна", {**fake([80]*4, [51]*4, [78]*4, [80]*4), (6, 3): None}, True),
         ("не оценено: гейт", fake([80]*4, [51]*4, [78]*4, [80]*4), False)]
    ok = True
    for want, d, g in T:
        v, out, missing = rule(d, g)
        good = v.split()[0] == want.split(":")[0].split()[0] and (want != "подтверждено только по CLS" or (out["CLS"]["conf"] and not out["far background"]["conf"]))
        print(("✅" if good else "❌"), want, "->", v); ok &= good
    print("ТЕСТ ПРАВИЛА:", "✅ все" if ok else "❌ есть провал"); sys.exit(0 if ok else 1)

data = {}
for c in (6, 7):
    for s in SEEDS:
        r = load(c, s)
        data[(c, s)] = None if r is None else {k: float(r[k]) * 100 for k in ("left", "upper", "cls_left", "cls_upper")}
gate_ok = all(v >= 20 for v in GATE.values())
print("Гейт (зерно 0, эпоха 40, r ≥ 20%):", GATE, "->", "✅" if gate_ok else "❌")
report(data, gate_ok)
