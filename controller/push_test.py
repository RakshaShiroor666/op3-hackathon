import os, time
import numpy as np
import mujoco
import mujoco.viewer
from op3_ctrl import Controller

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
d = mujoco.MjData(m)
torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_link")
mass = float(np.sum(m.body_mass))

DV = 11.4          # push strength in m/s (try 0.5 or 0.6 to find the limit)
PUSH_DUR = 0.1    # seconds
FIRST = 4.0       # first push time
PERIOD = 4.0      # time between pushes

ctrl = Controller(m)
last_k = -1
survived = 0
falls = 0


def push_now(t):
    """Return (force_x, push_number) for this moment."""
    if t < FIRST:
        return 0.0, -1
    k = int((t - FIRST) // PERIOD)
    t0 = FIRST + k * PERIOD
    if t - t0 < PUSH_DUR:
        sgn = 1.0 if k % 2 == 0 else -1.0
        return sgn * mass * DV / PUSH_DUR, k
    return 0.0, -1


def restart():
    global ctrl, last_k
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    ctrl = Controller(m)
    last_k = -1


with mujoco.viewer.launch_passive(m, d) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = torso
    viewer.cam.distance = 0.9
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -5

    wall0 = time.time()
    while viewer.is_running():
        viewer.cam.distance = 0.9
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -5
        while d.time < time.time() - wall0:
            f, k = push_now(d.time)
            d.xfrc_applied[torso][0] = f
            if k >= 0 and k != last_k:
                last_k = k
                if k > 0:
                    survived += 1
                direction = "FORWARD" if k % 2 == 0 else "BACKWARD"
                print(f"t={d.time:6.1f}s  push #{k+1} {direction}   survived so far: {survived}   falls: {falls}")
            d.ctrl[:] = ctrl.step(d)
            mujoco.mj_step(m, d)
            if d.xpos[torso][2] < 0.196:
                falls += 1
                print(f"*** FELL at t={d.time:.2f}s  (total falls: {falls}) - restarting ***")
                restart()
                wall0 = time.time()
                break
        viewer.sync()
        time.sleep(0.004)