import os, time
import numpy as np
import mujoco
from op3_ctrl import Controller

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
torso, LF, RF = B("body_link"), B("l_ank_roll_link"), B("r_ank_roll_link")
mass = float(np.sum(m.body_mass))
DV, PUSH_DUR, T_END = 0.4, 0.1, 31.0
MIN_LIFT = 0.035


def run(params, t_fwd=4.0, t_bwd=8.0):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ctrl = Controller(m, **params)
    zref = None
    minL, minR = 9.0, 9.0
    while d.time < T_END:
        t = d.time
        f = 0.0
        if t_fwd <= t < t_fwd + PUSH_DUR:
            f = mass * DV / PUSH_DUR
        elif t_bwd <= t < t_bwd + PUSH_DUR:
            f = -mass * DV / PUSH_DUR
        d.xfrc_applied[torso][0] = f
        cmd = 1 if 12.0 <= t < 19.5 else 2 if 21.0 <= t < 28.5 else 0
        d.ctrl[:] = ctrl.step(d, cmd)
        mujoco.mj_step(m, d)
        g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        if d.xpos[torso][2] < 0.196 or g[2] > -0.7:
            return False, d.time, minL, minR
        if zref is None and d.time >= 3.5:
            zref = (d.xpos[LF][2], d.xpos[RF][2])
        if zref is not None:
            flatL = d.xmat[LF][8] > 0.9
            flatR = d.xmat[RF][8] > 0.9
            if 14.0 <= t <= 19.0:
                minL = min(minL, (d.xpos[LF][2] - zref[0]) if flatL else -1.0)
            if 23.0 <= t <= 28.0:
                minR = min(minR, (d.xpos[RF][2] - zref[1]) if flatR else -1.0)
    return True, d.time, minL, minR


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    N = 800
    good, tried = [], []
    t0 = time.time()
    for i in range(N):
        params = dict(
            shift_phi=float(rng.uniform(0.05, 0.30)),
            shift_sign=float(rng.choice([1.0, -1.0])),
            lift_a=float(rng.uniform(0.7, 1.0)),
            lift_dir=float(rng.choice([1.0, -1.0])),
            kp_roll=float(rng.uniform(0.0, 4.0)),
            kd_roll=float(rng.uniform(0.0, 0.4)),
            roll_sign=float(rng.choice([1.0, -1.0])),
        )
        ok, tf, lL, lR = run(params)
        tried.append((min(lL, lR) if ok else -9 + tf / 100, tf, params))
        if ok and lL >= MIN_LIFT and lR >= MIN_LIFT:
            if all(run(params, a, b)[0] for a, b in [(3.6, 7.7), (4.4, 8.4)]):
                good.append((min(lL, lR), params))
        if (i + 1) % 50 == 0:
            print(f"{i+1}/{N}  passes: {len(good)}  {time.time()-t0:.0f}s")

    if good:
        good.sort(key=lambda x: -x[0])
        print("\nPASSED. Copy the first line's values into DEFAULTS in op3_ctrl.py:")
        for lift, p in good[:5]:
            print(f"  min lift {100*lift:.1f} cm ", {k: round(v, 3) for k, v in p.items()})
    else:
        tried.sort(key=lambda x: -x[0])
        print("\nNo pass. Closest tries (score, fall time, params):")
        for sc, tf, p in tried[:6]:
            print(f"  score {sc:.3f}  ended {tf:.1f}s ", {k: round(v, 3) for k, v in p.items()})