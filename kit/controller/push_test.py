import os, time
import numpy as np
import mujoco
import mujoco.viewer
from kit.controller.op3_ctrl import Controller

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
d = mujoco.MjData(m)
ctrl = Controller(m)
torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_link")
mass = float(np.sum(m.body_mass))

DV = 0.4          # m/s, as in L1
PUSH_DUR = 0.1    # s
pushes = [(4.0, +1.0), (8.0, -1.0)]   # (time, direction): forward at 4 s, backward at 8 s

def apply_push(t):
    d.xfrc_applied[torso][:] = 0
    for t0, sgn in pushes:
        if t0 <= t < t0 + PUSH_DUR:
            d.xfrc_applied[torso][0] = sgn * mass * DV / PUSH_DUR

fell = False
with mujoco.viewer.launch_passive(m, d) as viewer:
    wall0 = time.time()
    next_print = 0.0
    while viewer.is_running():
        while d.time < time.time() - wall0:
            apply_push(d.time)
            d.ctrl[:] = ctrl.step(d)
            mujoco.mj_step(m, d)
            if d.xpos[torso][2] < 0.196 and not fell:
                fell = True
                print(f"FELL at t={d.time:.2f}")
        if d.time >= next_print:
            print(f"t={d.time:5.2f} z={d.xpos[torso][2]:.3f}")
            next_print += 0.5
        viewer.sync()
        time.sleep(0.004)