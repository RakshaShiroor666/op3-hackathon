# import os
# import numpy as np
# import mujoco
# from op3_ctrl import Controller

# HERE = os.path.dirname(os.path.abspath(__file__))
# m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
# torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_link")
# mass = float(np.sum(m.body_mass))


# def survives(dv, sgn):
#     d = mujoco.MjData(m)
#     mujoco.mj_forward(m, d)
#     c = Controller(m)
#     while d.time < 20.0:
#         f = sgn * mass * dv / 0.6 if 6.0 <= d.time < 6.1 else 0.0
#         d.xfrc_applied[torso][0] = f
#         d.ctrl[:] = c.step(d)
#         mujoco.mj_step(m, d)
#         g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
#         if d.xpos[torso][2] < 0.196 or g[2] > -0.7:
#             return False
#     return True


# for dv in np.arange(0.3, 1.0, 0.1):
#     print(f"dv={dv:.1f}  forward: {'OK  ' if survives(dv, 1) else 'FALL'}   backward: {'OK  ' if survives(dv, -1) else 'FALL'}")

import os
import numpy as np
import mujoco
from op3_ctrl import Controller

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_link")
mass = float(np.sum(m.body_mass))
T_PUSH = 6.0


def trial(dv, sgn):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    c = Controller(m)
    peak_v, peak_lean, ok = 0.0, 0.0, True
    while d.time < T_PUSH + 6.0:
        f = sgn * mass * dv / 0.6 if T_PUSH <= d.time < T_PUSH + 0.1 else 0.0
        d.xfrc_applied[torso][0] = f
        d.ctrl[:] = c.step(d)
        mujoco.mj_step(m, d)
        g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        if d.time >= T_PUSH:
            peak_v = max(peak_v, abs(float(d.qvel[0])))
            peak_lean = max(peak_lean, abs(float(g[0])))
        if d.xpos[torso][2] < 0.196 or g[2] > -0.7:
            ok = False
            break
    return ok, peak_v, peak_lean


for dv in (0.3, 0.4, 0.5, 0.7, 0.9, 1.4, 2.0, 3.0):
    rf, vf, lf = trial(dv, 1)
    rb, vb, lb = trial(dv, -1)
    print(f"dv={dv:.1f}  fwd {'OK  ' if rf else 'FALL'} (peak speed {vf:.2f}, lean {lf:.2f})   "
          f"bwd {'OK  ' if rb else 'FALL'} (peak speed {vb:.2f}, lean {lb:.2f})")