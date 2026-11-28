import os, time
import numpy as np
import mujoco
from walker import Walker, WALK_DEFAULTS

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
torso, LF, RF = B("body_link"), B("l_ank_roll_link"), B("r_ank_roll_link")
DT = m.opt.timestep
T_SETTLE, VX = 2.0, 0.10


def run_l2(params, goal=3.0, t_max_walk=40.0):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ctrl = Walker(m, **params)
    o = dict(fell=False, t_goal=None, drift=0.0, dx=0.0, steps_l=0, steps_r=0,
             both=0.0, stand=9.0, end=0.0)
    state, zref, x0, y0, t_cmd, t_stop = "settle", None, 0.0, 0.0, 0.0, 0.0
    up = dict(l=False, r=False)
    speeds = []
    while True:
        t = d.time
        if state == "settle" and t >= T_SETTLE:
            zref = (d.xpos[LF][2], d.xpos[RF][2])
            x0, y0 = d.xpos[torso][0], d.xpos[torso][1]
            t_cmd, state = t, "walk"
        d.ctrl[:] = ctrl.step(d, VX if state == "walk" else 0.0)
        mujoco.mj_step(m, d)
        o["end"] = d.time
        g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        if d.xpos[torso][2] < 0.196 or g[2] > -0.7:
            o["fell"] = True
            return o
        if state == "walk":
            hL, hR = d.xpos[LF][2] - zref[0], d.xpos[RF][2] - zref[1]
            for key, h in (("l", hL), ("r", hR)):
                if h > 0.010:
                    up[key] = True
                elif h < 0.004 and up[key]:
                    up[key] = False
                    o["steps_" + key] += 1
            if hL > 0.008 and hR > 0.008:
                o["both"] += DT
            dx = d.xpos[torso][0] - x0
            o["dx"] = max(o["dx"], dx)
            o["drift"] = max(o["drift"], abs(d.xpos[torso][1] - y0))
            if dx >= goal:
                o["t_goal"], t_stop, state = t - t_cmd, t, "stop"
            elif t - t_cmd > t_max_walk:
                return o
        elif state == "stop":
            if t - t_stop >= 2.0:
                speeds.append(float(np.hypot(d.qvel[0], d.qvel[1])))
            if t - t_stop >= 7.0:
                o["stand"] = max(speeds) if speeds else 9.0
                return o


def passes(o):
    return (not o["fell"] and o["t_goal"] is not None and o["drift"] <= 0.25
            and o["steps_l"] >= 5 and o["steps_r"] >= 5 and o["both"] < 0.1
            and o["stand"] < 0.03)


def sample(rng):
    return dict(T=float(rng.uniform(0.6, 1.2)), k_v=float(rng.uniform(1.0, 4.0)),
                lift_h=float(rng.uniform(0.012, 0.035)), x_off=float(rng.uniform(-0.025, 0.025)),
                sway=float(rng.uniform(0.06, 0.25)), sway_lead=float(rng.uniform(-0.08, 0.15)),
                fb=float(rng.uniform(0.0, 1.0)), xdir=float(rng.choice([1.0, -1.0])))


if __name__ == "__main__":
    rng = np.random.default_rng(2)
    N = 1500
    good, tried = [], []
    t0 = time.time()
    for i in range(N):
        p = sample(rng)
        q = run_l2(p, goal=0.6, t_max_walk=12.0)       # quick filter first
        if not q["fell"] and q["t_goal"] is not None and q["drift"] < 0.2:
            o = run_l2(p)                              # then the full L2 test
            tried.append((o["dx"], o, p))
            if passes(o):
                good.append((o["t_goal"], o, p))
        else:
            tried.append((q["dx"], q, p))
        if (i + 1) % 50 == 0:
            print(f"{i+1}/{N}  passes: {len(good)}  {time.time()-t0:.0f}s")

    if good:
        good.sort(key=lambda x: x[0])
        print("\nPASSED. Replace WALK_DEFAULTS in walker.py with the first line:")
        for tg, o, p in good[:5]:
            merged = dict(WALK_DEFAULTS)
            merged.update(p)
            line = "WALK_DEFAULTS = dict(" + ", ".join(f"{k}={v:.3f}" for k, v in merged.items()) + ")"
            print(f"\n# 3 m in {tg:.1f}s, drift {100*o['drift']:.0f} cm, steps L{o['steps_l']}/R{o['steps_r']}")
            print(line)
    else:
        tried.sort(key=lambda x: -x[0])
        print("\nNo pass. Closest tries:")
        for dx, o, p in tried[:6]:
            print(f"  dx={dx:.2f} m  fell={o['fell']}  drift={o['drift']:.2f}  "
                  f"steps={o['steps_l']}/{o['steps_r']}  both_up={o['both']:.2f}  stand={o['stand']:.3f}")
            print("    ", {k: round(v, 3) for k, v in p.items()})