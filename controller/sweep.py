import os, time
import numpy as np
import mujoco
from op3_ctrl import Controller

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_link")
mass = float(np.sum(m.body_mass))
DV, PUSH_DUR, T_END = 0.4, 0.1, 11.0


def run(params, t_fwd=4.0, t_bwd=8.0):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ctrl = Controller(m, **params)
    while d.time < T_END:
        t = d.time
        f = 0.0
        if t_fwd <= t < t_fwd + PUSH_DUR:
            f = mass * DV / PUSH_DUR
        elif t_bwd <= t < t_bwd + PUSH_DUR:
            f = -mass * DV / PUSH_DUR
        d.xfrc_applied[torso][0] = f
        d.ctrl[:] = ctrl.step(d)
        mujoco.mj_step(m, d)
        g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        if d.xpos[torso][2] < 0.196 or g[2] > -0.7:
            return False, d.time
    return True, d.time


rng = np.random.default_rng(0)
N = 1500
shifts = [(3.6, 7.7), (4.4, 8.4), (3.9, 8.3)]
good, best_fall = [], []
t0 = time.time()
for i in range(N):
    params = dict(
        sign=float(rng.choice([1.0, -1.0])),
        hip_sign=float(rng.choice([1.0, -1.0])),
        kp=float(np.exp(rng.uniform(np.log(0.5), np.log(6.0)))),
        kd=float(rng.uniform(0.0, 0.6)),
        hip_ratio=float(rng.uniform(0.0, 2.0)),
        ofs_hip=float(rng.uniform(-0.6, 0.6)),
        ofs_knee=float(rng.uniform(-0.8, 0.8)),
        ofs_ank=float(rng.uniform(-0.6, 0.6)),
    )
    ok, tf = run(params)
    best_fall.append((tf, params))
    if ok:
        if all(run(params, a, b)[0] for a, b in shifts):
            good.append(params)
    if (i + 1) % 100 == 0:
        print(f"{i+1}/{N}  robust passes: {len(good)}  {time.time()-t0:.0f}s")

if good:
    print("\nPASSED all tests. Paste the first one into DEFAULTS in op3_ctrl.py:")
    for p in good[:5]:
        print({k: round(v, 3) for k, v in p.items()})
else:
    best_fall.sort(key=lambda x: -x[0])
    print("\nNo pass. Latest falls:")
    for tf, p in best_fall[:6]:
        print(f"fell at {tf:.2f}s", {k: round(v, 3) for k, v in p.items()})