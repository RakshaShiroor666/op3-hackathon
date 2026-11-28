import os
import time
import numpy as np
import mujoco
import mujoco.viewer

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "kit", "scene.xml")

m = mujoco.MjModel.from_xml_path(MODEL_PATH)
d = mujoco.MjData(m)

TORSO = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_link")

d.ctrl[:] = 0.0  # all 20 joints target angle 0

def torso_state():
    R = d.xmat[TORSO].reshape(3, 3)
    g_body = R.T @ np.array([0.0, 0.0, -1.0])  # gravity direction seen from the torso
    return d.xpos[TORSO][2], g_body

with mujoco.viewer.launch_passive(m, d) as viewer:
    wall_start = time.time()
    next_print = 0.0
    while viewer.is_running():
        # keep simulation time in step with the real clock
        while d.time < time.time() - wall_start:
            mujoco.mj_step(m, d)
        if d.time >= next_print:
            z, g = torso_state()
            print(f"t={d.time:5.2f}  torso z={z:.3f}  gravity_in_body=({g[0]:+.2f}, {g[1]:+.2f}, {g[2]:+.2f})")
            next_print += 0.5
        viewer.sync()
        time.sleep(0.004)