import os
import numpy as np
import mujoco
from unified import Unified

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_link")
mass = float(np.sum(m.body_mass))
DV = 0.7


def trial(sgn, t_push):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    c = Unified(m)
    peak_v = 0.0
    while d.time < t_push + 8.0:
        f = sgn * mass * DV / 0.1 if t_push <= d.time < t_push + 0.1 else 0.0
        d.xfrc_applied[torso][0] = f
        d.ctrl[:] = c.step(d, 0.0, 0.0, 0)
        mujoco.mj_step(m, d)
        if d.time >= t_push:
            peak_v = max(peak_v, abs(float(d.qvel[0])))
        g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        if d.xpos[torso][2] < 0.196 or g[2] > -0.7:
            return False, peak_v
    return True, peak_v


allok = True
for t_push in (4.0, 5.0, 6.5):
    for sgn, name in ((1, "forward"), (-1, "backward")):
        ok, pv = trial(sgn, t_push)
        allok &= ok
        print(f"push at {t_push}s {name}: {'SURVIVED' if ok else 'FELL'} (peak speed {pv:.2f} m/s)")
print("L4(c) at dv=0.7:", "PASS" if allok else "FAIL")