import os
import numpy as np
import mujoco
from walker import Walker

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_link")
mass = float(np.sum(m.body_mass))


def survives(dv, sgn, t_push=3.0):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    c = Walker(m)
    while d.time < t_push + 6.0:
        f = sgn * mass * dv / 0.1 if t_push <= d.time < t_push + 0.1 else 0.0
        d.xfrc_applied[torso][0] = f
        d.ctrl[:] = c.step(d, 0.0, 0.0)
        mujoco.mj_step(m, d)
        g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        if d.xpos[torso][2] < 0.196 or g[2] > -0.7:
            return False
    return True


for dv in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
    f = all(survives(dv, 1, t) for t in (3.0, 3.3))
    b = all(survives(dv, -1, t) for t in (3.0, 3.3))
    print(f"dv={dv:.1f}  forward: {'OK  ' if f else 'FALL'}  backward: {'OK  ' if b else 'FALL'}")