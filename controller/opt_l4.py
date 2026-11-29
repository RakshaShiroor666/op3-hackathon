import sys, time, io, contextlib
import numpy as np
import mujoco
from walker import Walker, WALK_DEFAULTS
from terrain import build, run_headless
from sweep_l3 import run_walk
from sweep_walk import run_l2, passes
from course import CourseCmd, m as cm

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
BUDGET = 1500
KEYS = ("T", "k_v", "lift_h", "x_off", "sway", "sway_lead", "fb")
FREE = dict(T=(0.7, 1.1), k_v=(0.9, 2.2), lift_h=(0.020, 0.045), x_off=(-0.04, 0.04),
            sway=(0.08, 0.25), sway_lead=(-0.05, 0.15), fb=(0.2, 1.0))
base = {k: WALK_DEFAULTS[k] for k in KEYS}
base["xdir"] = WALK_DEFAULTS["xdir"]
MS, MR = build("slope"), build("rough")
torso = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_BODY, "body_link")
DONE = 50.0


def run_course(p):
    d = mujoco.MjData(cm)
    mujoco.mj_forward(cm, d)
    ctrl, cmd = Walker(cm, **p), CourseCmd()
    with contextlib.redirect_stdout(io.StringIO()):
        while not cmd.done and d.time < 100:
            vx, wz = cmd.update(d)
            d.ctrl[:] = ctrl.step(d, vx, wz)
            mujoco.mj_step(cm, d)
            g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
            if d.xpos[torso][2] < 0.196 or g[2] > -0.7:
                return False
    return cmd.done and cmd.err <= 0.2 and (d.time - cmd.t0) <= 80


def evaluate(p):
    full = {**WALK_DEFAULTS, **p}
    score = 0.0
    for model, kind, goal in ((MS, "slope", 2.0), (MR, "rough", 3.0)):
        o = run_headless(model, kind, full)
        if (not o["fell"]) and o["t_goal"] is not None and o["t_goal"] < 50:
            score += 10.0
        else:
            score += 5.0 * o["dx"] / goal - (1.0 if o["fell"] else 0.0)
    if score < 20.0:
        return score
    if not passes(run_l2(full)):
        return 20.0
    o = run_walk(p, None, 0.10, 3.0, 60.0, push=0.2)
    if o["fell"] or o["t_goal"] is None or o["t_goal"] > 55:
        return 30.0
    if not run_course(p):
        return 40.0
    return DONE


def clip(p):
    for k, (lo, hi) in FREE.items():
        p[k] = float(np.clip(p[k], lo, hi))
    return p


t0 = time.time()
parent = clip(dict(base))
ps = evaluate(parent)
print(f"start score {ps:.1f} / {DONE:.0f}")
gen = 0
while time.time() - t0 < BUDGET and ps < DONE:
    s = 0.15 * max(0.2, 1 - gen / 40)
    best = None
    for _ in range(10):
        c = dict(parent)
        for k, (lo, hi) in FREE.items():
            c[k] += float(rng.normal(0, s * (hi - lo)))
        c = clip(c)
        sc = evaluate(c)
        print(".", end="", flush=True)
        if best is None or sc > best[0]:
            best = (sc, c)
    if best[0] > ps:
        ps, parent = best
    gen += 1
    print(f"\ngen {gen}: score {ps:.1f} / {DONE:.0f}  ({time.time()-t0:.0f}s)")

print()
if ps >= DONE:
    print("PASSED slope + rough + L2 + pushes + course. Put this in walker.py:")
    merged = {**WALK_DEFAULTS, **parent}
    print("WALK_DEFAULTS = dict(" + ", ".join(f"{k}={v:.3f}" for k, v in merged.items()) + ")")
else:
    print(f"No full pass. Best score {ps:.1f}:")
    print({k: round(v, 3) for k, v in parent.items()})