import sys, time
import numpy as np
from walker import WALK_DEFAULTS
from sweep_l3 import run_walk
from sweep_walk import run_l2, passes

mode = sys.argv[1] if len(sys.argv) > 1 else "c"
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
BUDGET = 600   # stop after 10 minutes and print the best found
KEYS = ("T", "k_v", "lift_h", "x_off", "sway", "sway_lead", "fb")

if mode == "c":
    VX, PUSH, TMAX, LIMIT = 0.25, 0.0, 20.0, 18.0
    FREE = dict(T=(0.40, 1.0), k_v=(0.8, 4.5), lift_h=(0.010, 0.040), x_off=(-0.03, 0.03),
                sway=(0.04, 0.30), sway_lead=(-0.10, 0.20), fb=(0.0, 1.0))
else:
    VX, PUSH, TMAX, LIMIT = 0.10, 0.2, 60.0, 50.0
    FREE = dict(T=(0.5, 1.2), k_v=(0.8, 4.5), lift_h=(0.018, 0.040), x_off=(-0.03, 0.03),
                sway=(0.04, 0.30), sway_lead=(-0.10, 0.20), fb=(0.0, 1.0))

base = {k: WALK_DEFAULTS[k] for k in KEYS}
base["xdir"] = WALK_DEFAULTS["xdir"]
print("starting from your L2 gait:", {k: round(v, 3) for k, v in base.items()})


def evaluate(p):
    if mode == "c":
        o = run_walk({}, p, VX, 3.0, TMAX, push=PUSH)
    else:
        o = run_walk(p, None, VX, 3.0, TMAX, push=PUSH)
        if o["t_goal"] is not None and not o["fell"]:
            if not passes(run_l2({**WALK_DEFAULTS, **p})):
                return o["dx"] - 1.0, o      # passes pushes but breaks L2: penalise
    if o["t_goal"] is not None and not o["fell"]:
        return 100.0 - o["t_goal"], o
    return o["dx"] - (0.3 if o["fell"] else 0.0), o


def clip(p):
    for k, (lo, hi) in FREE.items():
        p[k] = float(np.clip(p[k], lo, hi))
    return p


def rand_start():
    p = dict(base)
    for k, (lo, hi) in FREE.items():
        p[k] = float(rng.uniform(lo, hi))
    return p


t0 = time.time()
best_all, best_score = None, -9
for restart in range(6):
    if time.time() - t0 > BUDGET:
        break
    parent = clip(dict(base)) if restart == 0 else rand_start()
    ps, po = evaluate(parent)
    for gen in range(12):
        s = 0.20 * (1 - gen / 12) + 0.03
        cands = []
        for _ in range(12):
            if time.time() - t0 > BUDGET:
                break
            c = dict(parent)
            for k, (lo, hi) in FREE.items():
                c[k] += float(rng.normal(0, s * (hi - lo)))
            c = clip(c)
            sc, o = evaluate(c)
            print(".", end="", flush=True)
            cands.append((sc, c, o))
        if not cands:
            break
        sc, c, o = max(cands, key=lambda x: x[0])
        if sc > ps:
            ps, parent, po = sc, c, o
        if ps >= 100 - LIMIT:
            break
    print(f"\nrestart {restart}: score {ps:.2f}  dx={po['dx']:.2f}  fell={po['fell']}  t_goal={po['t_goal']}  ({time.time()-t0:.0f}s)")
    if ps > best_score:
        best_score, best_all = ps, (parent, po)
    if best_score >= 100 - LIMIT:
        break

p, o = best_all
print()
if best_score >= 100 - LIMIT:
    print(f"PASSED: 3 m in {o['t_goal']:.1f}s")
    if mode == "c":
        print("Put this in walker.py:")
        print("FAST_DEFAULTS = dict(" + ", ".join(f"{k}={v:.3f}" for k, v in p.items()) + ")")
    else:
        merged = dict(WALK_DEFAULTS)
        merged.update(p)
        ok = passes(run_l2(merged))
        print("still passes L2:", ok)
        print("Put this in walker.py:")
        print("WALK_DEFAULTS = dict(" + ", ".join(f"{k}={v:.3f}" for k, v in merged.items()) + ")")
else:
    print(f"No pass. Best reached dx={o['dx']:.2f} m, fell={o['fell']}")
    print({k: round(v, 3) for k, v in p.items()})