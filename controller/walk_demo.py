import os, time
import numpy as np
import mujoco
import mujoco.viewer
from walker import Walker

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
d = mujoco.MjData(m)
torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_link")
VX = 0.10

ctrl = Walker(m)
state, x0, y0, t_cmd, t_stop, next_print = "settle", 0.0, 0.0, 0.0, 0.0, 0.0


def restart():
    global ctrl, state, next_print
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    ctrl = Walker(m)
    state, next_print = "settle", 0.0


with mujoco.viewer.launch_passive(m, d) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = torso
    wall0 = time.time()
    while viewer.is_running():
        while d.time < time.time() - wall0:
            t = d.time
            if state == "settle" and t >= 2.0:
                state, t_cmd = "walk", t
                x0, y0 = d.xpos[torso][0], d.xpos[torso][1]
                print(f"t={t:5.1f}s  START walking at {VX} m/s")
            d.ctrl[:] = ctrl.step(d, VX if state == "walk" else 0.0)
            mujoco.mj_step(m, d)
            dx, dy = d.xpos[torso][0] - x0, d.xpos[torso][1] - y0
            if state == "walk" and dx >= 3.0:
                state, t_stop = "stop", d.time
                print(f"t={d.time:5.1f}s  REACHED 3 m in {d.time - t_cmd:.1f}s (limit 40 s), now standing still")
            if state == "stop" and d.time - t_stop >= 7.0:
                print("=== finished, restarting ===")
                restart(); wall0 = time.time(); break
            if state in ("walk", "stop") and d.time >= next_print:
                print(f"   t={d.time:5.1f}  forward={dx:5.2f} m  sideways={dy:+5.2f} m  torso z={d.xpos[torso][2]:.3f}")
                next_print += 1.0
            if d.xpos[torso][2] < 0.196:
                print(f"*** FELL at t={d.time:.1f}s - restarting ***")
                restart(); wall0 = time.time(); break
        viewer.cam.distance = 1.0
        viewer.cam.azimuth = 140      # side view; try 180 if it shows the wrong side
        viewer.cam.elevation = -5
        viewer.sync()
        time.sleep(0.004)