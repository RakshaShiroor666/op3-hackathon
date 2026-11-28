import os, sys, time
import numpy as np
import mujoco
from walker import Walker, WALK_DEFAULTS, TURN_DEFAULTS
from sweep_walk import run_l2, passes, sample

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_link")
mass = float(np.sum(m.body_mass))


def yaw_of(d):
    R = d.xmat[torso].reshape(3, 3)
    return float(np.arctan2(R[1, 0], R[0, 0]))


def fell(d):
    g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
    return d.xpos[torso][2] < 0.196 or g[2] > -0.7


def run_turn(params, wz=0.3):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    c = Walker(m, **params)
    o = dict(fell=False, t_turn=None, move=0.0)
    started, tc, p0 = False, 0.0, None
    while d.time < 30.0:
        if not started and d.time >= 2.0:
            started, tc, p0 = True, d.time, d.xpos[torso][:2].copy()
        d.ctrl[:] = c.step(d, 0.0, wz if started else 0.0)
        mujoco.mj_step(m, d)
        if fell(d):
            o["fell"] = True
            return o
        if started:
            o["move"] = max(o["move"], float(np.linalg.norm(d.xpos[torso][:2] - p0)))
            y = yaw_of(d)
            if y < -0.5:                       # turning the wrong way
                return o
            if y >= np.pi / 2:
                o["t_turn"] = d.time - tc
                return o
    return o


def run_walk(params, fast, vx, goal, t_max, push=0.0):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    c = Walker(m, fast=fast, **params)
    o = dict(fell=False, t_goal=None, dx=0.0, drift=0.0)
    started, tc, x0, y0 = False, 0.0, 0.0, 0.0
    while True:
        t = d.time
        if not started and t >= 2.0:
            started, tc = True, t
            x0, y0 = float(d.xpos[torso][0]), float(d.xpos[torso][1])
        f = 0.0
        if started and push > 0:
            n = int((t - tc) // 4.0)
            if n >= 1 and (t - tc - 4.0 * n) < 0.1:
                f = (1.0 if n % 2 else -1.0) * mass * push / 0.1
        d.xfrc_applied[torso][1] = f
        wz = float(np.clip(-1.5 * yaw_of(d), -0.25, 0.25)) if started else 0.0
        d.ctrl[:] = c.step(d, vx if started else 0.0, wz)
        mujoco.mj_step(m, d)
        if fell(d):
            o["fell"] = True
            return o
        if started:
            dx = d.xpos[torso][0] - x0
            o["dx"] = max(o["dx"], float(dx))
            o["drift"] = max(o["drift"], float(abs(d.xpos[torso][1] - y0)))
            if dx >= goal:
                o["t_goal"] = t - tc
                return o
            if t - tc > t_max:
                return o


def show(p, base):
    merged = dict(base)
    merged.update(p)
    return ", ".join(f"{k}={v:.3f}" for k, v in merged.items())


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "turn"
    rng = np.random.default_rng(3)
    t0 = time.time()

    if mode == "turn":
        good, tried = [], []
        for i in range(150):
            p = dict(turn_k=float(rng.uniform(0.15, 1.0)), turn_sign=float(rng.choice([1.0, -1.0])))
            o = run_turn(p)
            ok = (not o["fell"]) and o["t_turn"] is not None and o["t_turn"] < 20 and o["move"] < 0.25
            (good if ok else tried).append((o["move"], o["t_turn"], p))
            if (i + 1) % 25 == 0:
                print(f"{i+1}/150  passes: {len(good)}  {time.time()-t0:.0f}s")
        if good:
            good.sort(key=lambda x: x[0])
            print("\nPASSED. Replace TURN_DEFAULTS in walker.py with the first line:")
            for mv, tt, p in good[:4]:
                print(f"\n# 90 deg in {tt:.1f}s, moved {100*mv:.0f} cm")
                print(f"TURN_DEFAULTS = dict(turn_k={p['turn_k']:.3f}, turn_sign={p['turn_sign']:.1f})")
        else:
            print("\nNo pass. Sample tries (move, t_turn, params):")
            for r in tried[:6]:
                print(r)

    elif mode == "b":
        o = run_walk({}, None, 0.10, 3.0, 60.0, push=0.2)
        print("current gait with side pushes:", o)
        if not o["fell"] and o["t_goal"] is not None and o["t_goal"] < 55:
            print("PASS already. Nothing to change for L3(b).")
            sys.exit()
        good = []
        for i in range(400):
            p = sample(np.random.default_rng(1000 + i))
            o = run_walk(p, None, 0.10, 3.0, 60.0, push=0.2)
            if not o["fell"] and o["t_goal"] is not None and o["t_goal"] < 55:
                if passes(run_l2(p)):
                    good.append((o["t_goal"], p))
            if (i + 1) % 25 == 0:
                print(f"{i+1}/400  passes: {len(good)}  {time.time()-t0:.0f}s")
        if good:
            good.sort(key=lambda x: x[0])
            print("\nPASSED (also still passes L2). Replace WALK_DEFAULTS in walker.py:")
            for tg, p in good[:3]:
                print(f"\n# 3 m in {tg:.1f}s with side pushes")
                print("WALK_DEFAULTS = dict(" + show(p, WALK_DEFAULTS) + ")")
        else:
            print("No pass.")

    elif mode == "c":
        good, tried = [], []
        for i in range(500):
            p = dict(T=float(rng.uniform(0.45, 0.9)), k_v=float(rng.uniform(1.0, 4.0)),
                     lift_h=float(rng.uniform(0.012, 0.035)), x_off=float(rng.uniform(-0.025, 0.025)),
                     sway=float(rng.uniform(0.06, 0.25)), sway_lead=float(rng.uniform(-0.08, 0.15)),
                     fb=float(rng.uniform(0.0, 1.0)), xdir=1.0)
            o = run_walk({}, p, 0.25, 3.0, 20.0)
            tried.append((o["dx"], o["fell"], p))
            if not o["fell"] and o["t_goal"] is not None and o["t_goal"] < 19.0:
                good.append((o["t_goal"], p))
            if (i + 1) % 25 == 0:
                print(f"{i+1}/500  passes: {len(good)}  {time.time()-t0:.0f}s")
        if good:
            good.sort(key=lambda x: x[0])
            print("\nPASSED. Replace FAST_DEFAULTS in walker.py with the first line:")
            for tg, p in good[:3]:
                print(f"\n# 3 m in {tg:.1f}s")
                print("FAST_DEFAULTS = dict(" + ", ".join(f"{k}={v:.3f}" for k, v in p.items()) + ")")
        else:
            tried.sort(key=lambda x: -x[0])
            print("\nNo pass. Closest (distance, fell, params):")
            for dx, f, p in tried[:5]:
                print(f"  {dx:.2f} m fell={f}", {k: round(v, 3) for k, v in p.items()})