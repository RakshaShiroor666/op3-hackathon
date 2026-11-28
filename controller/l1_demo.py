import os, time
import numpy as np
import mujoco
import mujoco.viewer
from op3_ctrl import Controller

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
d = mujoco.MjData(m)
B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
torso, LF, RF = B("body_link"), B("l_ank_roll_link"), B("r_ank_roll_link")
mass = float(np.sum(m.body_mass))
DV, PUSH_DUR = 0.4, 0.1

ctrl = Controller(m)
zref = None
events = {4.0: "FORWARD push", 8.0: "BACKWARD push", 12.0: "lift LEFT foot",
          19.5: "put left foot down", 21.0: "lift RIGHT foot", 28.5: "put right foot down"}
shown = set()
next_print = 0.0


def restart():
    global ctrl, zref, shown, next_print
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    ctrl = Controller(m)
    zref, shown, next_print = None, set(), 0.0


with mujoco.viewer.launch_passive(m, d) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = torso
    wall0 = time.time()
    while viewer.is_running():
        while d.time < time.time() - wall0:
            t = d.time
            f = 0.0
            if 4.0 <= t < 4.0 + PUSH_DUR:
                f = mass * DV / PUSH_DUR
            elif 8.0 <= t < 8.0 + PUSH_DUR:
                f = -mass * DV / PUSH_DUR
            d.xfrc_applied[torso][0] = f
            cmd = 1 if 12.0 <= t < 19.5 else 2 if 21.0 <= t < 28.5 else 0
            d.ctrl[:] = ctrl.step(d, cmd)
            mujoco.mj_step(m, d)
            for te, name in events.items():
                if t >= te and te not in shown:
                    shown.add(te)
                    print(f"t={t:5.1f}s  {name}")
            if zref is None and d.time >= 3.5:
                zref = (d.xpos[LF][2], d.xpos[RF][2])
            if zref and d.time >= next_print:
                hl = 100 * (d.xpos[LF][2] - zref[0])
                hr = 100 * (d.xpos[RF][2] - zref[1])
                print(f"   t={d.time:5.1f}  torso z={d.xpos[torso][2]:.3f}  left lift={hl:5.1f} cm  right lift={hr:5.1f} cm")
                next_print += 1.0
            if d.xpos[torso][2] < 0.196:
                print(f"*** FELL at t={d.time:.1f}s - restarting ***")
                restart(); wall0 = time.time(); break
            if d.time >= 36.0:
                print("=== test finished, restarting ===")
                restart(); wall0 = time.time(); break
        viewer.cam.distance = 0.9
        viewer.cam.azimuth = 120
        viewer.cam.elevation = -5
        viewer.sync()
        time.sleep(0.004)