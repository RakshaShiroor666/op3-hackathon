import sys, time
import numpy as np
import mujoco
from walker import Walker, WALK_DEFAULTS
from sweep_l3 import run_walk
from sweep_walk import run_l2, passes
from course import CourseCmd, m as cm

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
BUDGET = 900
KEYS = ("T", "k_v", "lift_h", "x_off", "sway", "sway_lead", "fb")
FREE = dict(T=(0.7, 1.3), k_v=(0.8, 2.0), lift_h=(0.012, 0.035), x_off=(-0.03, 0.03),
            sway=(0.08, 0.25), sway_lead=(-0.05, 0.15), fb=(0.2, 1.0))
base = {k: WALK_DEFAULTS[k] for k in KEYS}
base["xdir"] = WALK_DEFAULTS["xdir"]
torso = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_BODY, "body_link")


def run_course(p):
    d = mujoco.MjData(cm)
    mujoco.mj_forward(cm, d)
    ctrl, cmd = Walker(cm, **p), CourseCmd()
    import io, contextlib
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
    o = run_walk(p, None, 0.10, 3.0, 60.0, push=0.2)
    if o["fell"] or o["t_goal"] is None or o["t_goal"] > 55:
        return o["dx"] - (0.3 if o["fell"] else 0.0), 0
    full = {**WALK_DEFAULTS, **p}
    if not passes(run_l2(full)):
        return 50.0, 1
    if not run_course(p):
        return 60.0, 2
    return 100.0 - o["t_goal"], 3


def clip(p):
    for k, (lo, hi) in FREE.items():
        p[k] = float(np.clip(p[k], lo, hi))
    return p


t0 = time.time()
parent = clip(dict(base))
ps, stage = evaluate(parent)
print(f"start score {ps:.1f} stage {stage}")
gen = 0
while time.time() - t0 < BUDGET and stage < 3:
    s = 0.15 * max(0.2, 1 - gen / 40)
    best = None
    for _ in range(10):
        c = dict(parent)
        for k, (lo, hi) in FREE.items():
            c[k] += float(rng.normal(0, s * (hi - lo)))
        c = clip(c)
        sc, st = evaluate(c)
        print(".", end="", flush=True)
        if best is None or sc > best[0]:
            best = (sc, st, c)
    if best[0] > ps:
        ps, stage, parent = best
    gen += 1
    print(f"\ngen {gen}: score {ps:.1f} stage {stage}/3  ({time.time()-t0:.0f}s)")

print()
if stage == 3:
    print("PASSED pushes + L2 + course. Put this in walker.py:")
    merged = {**WALK_DEFAULTS, **parent}
    print("WALK_DEFAULTS = dict(" + ", ".join(f"{k}={v:.3f}" for k, v in merged.items()) + ")")
else:
    print(f"No full pass. Best reached stage {stage}/3:")
    print({k: round(v, 3) for k, v in parent.items()})