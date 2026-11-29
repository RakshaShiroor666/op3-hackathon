import os, time
import numpy as np
import mujoco
import mujoco.viewer
from unified import Unified

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
d = mujoco.MjData(m)
torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_link")
mass = float(np.sum(m.body_mass))

DV = 0.6          # change this number to try other pushes
PUSH_DUR = 0.1    # keep the divisor below equal to this
FIRST, PERIOD = 4.0, 5.0

ctrl = Unified(m)
last_k, survived, falls = -1, 0, 0


def restart():
    global ctrl, last_k
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    ctrl = Unified(m)
    last_k = -1


with mujoco.viewer.launch_passive(m, d) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = torso
    wall0 = time.time()
    while viewer.is_running():
        while d.time < time.time() - wall0:
            t = d.time
            f, k = 0.0, -1
            if t >= FIRST:
                k = int((t - FIRST) // PERIOD)
                if (t - FIRST) - k * PERIOD < PUSH_DUR:
                    f = (1.0 if k % 2 == 0 else -1.0) * mass * DV / PUSH_DUR
                else:
                    k = -1
            d.xfrc_applied[torso][0] = f
            if k >= 0 and k != last_k:
                last_k = k
                print(f"t={t:5.1f}s  push #{k+1} {'FORWARD' if k % 2 == 0 else 'BACKWARD'}  dv={DV}")
            d.ctrl[:] = ctrl.step(d, 0.0, 0.0, 0)
            mujoco.mj_step(m, d)
            g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
            if d.xpos[torso][2] < 0.196 or g[2] > -0.7:
                falls += 1
                print(f"*** FELL at t={d.time:.1f}s (falls: {falls}) - restarting ***")
                restart()
                wall0 = time.time()
                break
        viewer.cam.distance = 0.9
        viewer.cam.azimuth = 90      # 90 = front, 0 = side
        viewer.cam.elevation = -5
        viewer.sync()
        time.sleep(0.004)