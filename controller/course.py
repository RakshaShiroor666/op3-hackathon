# import os, sys, time
# import numpy as np
# import mujoco
# from walker import Walker

# HERE = os.path.dirname(os.path.abspath(__file__))
# m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
# d = mujoco.MjData(m)
# torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_link")


# class CourseCmd:
#     def __init__(self, vx=0.10, wmax=0.3, lead=0.10):
#         self.vx, self.wmax, self.lead = vx, wmax, lead
#         self.state, self.done = "settle", False
#         self.t0 = self.t_stop = 0.0
#         self.x0 = self.y0 = 0.0
#         self.err = None

#     def yaw(self, dd):
#         R = dd.xmat[torso].reshape(3, 3)
#         return float(np.arctan2(R[1, 0], R[0, 0]))

#     def update(self, dd):
#         t = dd.time
#         x, y = float(dd.xpos[torso][0]), float(dd.xpos[torso][1])
#         yaw = self.yaw(dd)
#         hold = lambda ref: float(np.clip(1.5 * (ref - yaw), -0.25, 0.25))
#         if self.state == "settle":
#             if t >= 2.0:
#                 self.t0, self.x0, self.y0, self.state = t, x, y, "leg1"
#                 print(f"t={t:5.1f}s  leg 1: forward 2 m")
#             return 0.0, 0.0
#         if self.state == "leg1":
#             if x - self.x0 >= 2.0 - self.lead:
#                 self.state = "turn"
#                 print(f"t={t:5.1f}s  turn 90 deg left")
#             return self.vx, hold(0.0)
#         if self.state == "turn":
#             err = np.pi / 2 - yaw
#             if abs(err) < 0.05:
#                 self.state = "leg2"
#                 print(f"t={t:5.1f}s  leg 2: forward 1 m")
#             return 0.0, float(np.clip(2.0 * err, -self.wmax, self.wmax))
#         if self.state == "leg2":
#             if y >= self.y0 + 1.0 - self.lead:
#                 self.state, self.t_stop = "stop", t
#                 print(f"t={t:5.1f}s  stop")
#             return self.vx, hold(np.pi / 2)
#         if self.state == "stop":
#             if t - self.t_stop >= 4.0:
#                 self.done = True
#                 self.err = float(np.hypot(x - (self.x0 + 2.0), y - (self.y0 + 1.0)))
#             return 0.0, hold(np.pi / 2)


# def report(cmd, t):
#     total = t - cmd.t0
#     ok = cmd.err <= 0.25 and total <= 85
#     print(f"\nFinished in {total:.1f}s (limit 90), distance to target {cmd.err:.2f} m (limit 0.3)")
#     print("L3(a):", "PASS" if ok else "FAIL")


# def headless():
#     ctrl, cmd = Walker(m), CourseCmd()
#     while not cmd.done and d.time < 130:
#         vx, wz = cmd.update(d)
#         ctrl.head = cmd.head
#         d.ctrl[:] = ctrl.step(d, vx, wz)
#         mujoco.mj_step(m, d)
#         g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
#         if d.xpos[torso][2] < 0.196 or g[2] > -0.7:
#             print(f"FELL at t={d.time:.1f}s during '{cmd.state}'")
#             return
#     if cmd.done:
#         report(cmd, d.time)
#     else:
#         print("Ran out of time in state:", cmd.state)


# def view():
#     import mujoco.viewer
#     ctrl, cmd = Walker(m), CourseCmd()
#     with mujoco.viewer.launch_passive(m, d) as viewer:
#         viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
#         viewer.cam.trackbodyid = torso
#         wall0 = time.time()
#         while viewer.is_running() and not cmd.done:
#             while d.time < time.time() - wall0 and not cmd.done:
#                 vx, wz = cmd.update(d)
#                 d.ctrl[:] = ctrl.step(d, vx, wz)
#                 mujoco.mj_step(m, d)
#                 if d.xpos[torso][2] < 0.196:
#                     print(f"FELL at t={d.time:.1f}s")
#                     return
#             viewer.cam.distance = 1.6
#             viewer.cam.azimuth = 140
#             viewer.cam.elevation = -35
#             viewer.sync()
#             time.sleep(0.004)
#         if cmd.done:
#             report(cmd, d.time)


# if __name__ == "__main__":
#     view() if (len(sys.argv) > 1 and sys.argv[1] == "view") else headless()


import os, sys, time
import numpy as np
import mujoco
from walker import Walker

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
d = mujoco.MjData(m)
torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_link")


class CourseCmd:
    def __init__(self, vx=0.10, wmax=0.3, lead=0.10):
        self.vx, self.wmax, self.lead = vx, wmax, lead
        self.state, self.done = "settle", False
        self.t0 = self.t_stop = 0.0
        self.x0 = self.y0 = 0.0
        self.err = None
        self.head = 0.0

    def yaw(self, dd):
        R = dd.xmat[torso].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def update(self, dd):
        t = dd.time
        x, y = float(dd.xpos[torso][0]), float(dd.xpos[torso][1])
        yaw = self.yaw(dd)
        self.head = 0.8 if self.state in ("leg1", "turn") and (self.state == "turn" or x - self.x0 >= 1.5) else 0.0
        hold = lambda ref: float(np.clip(1.5 * (ref - yaw), -0.25, 0.25))
        if self.state == "settle":
            if t >= 2.0:
                self.t0, self.x0, self.y0, self.state = t, x, y, "leg1"
                print(f"t={t:5.1f}s  leg 1: forward 2 m")
            return 0.0, 0.0
        if self.state == "leg1":
            if x - self.x0 >= 2.0 - self.lead:
                self.state = "turn"
                print(f"t={t:5.1f}s  turn 90 deg left")
            return self.vx, hold(0.0)
        if self.state == "turn":
            err = np.pi / 2 - yaw
            if abs(err) < 0.05:
                self.state = "leg2"
                print(f"t={t:5.1f}s  leg 2: forward 1 m")
            return 0.0, float(np.clip(2.0 * err, -self.wmax, self.wmax))
        if self.state == "leg2":
            if y >= self.y0 + 1.0 - self.lead:
                self.state, self.t_stop = "stop", t
                print(f"t={t:5.1f}s  stop")
            return self.vx, hold(np.pi / 2)
        if self.state == "stop":
            if t - self.t_stop >= 4.0:
                self.done = True
                self.err = float(np.hypot(x - (self.x0 + 2.0), y - (self.y0 + 1.0)))
            return 0.0, hold(np.pi / 2)


def report(cmd, t):
    total = t - cmd.t0
    ok = cmd.err <= 0.25 and total <= 85
    print(f"\nFinished in {total:.1f}s (limit 90), distance to target {cmd.err:.2f} m (limit 0.3)")
    print("L3(a):", "PASS" if ok else "FAIL")


def headless():
    ctrl, cmd = Walker(m), CourseCmd()
    while not cmd.done and d.time < 130:
        vx, wz = cmd.update(d)
        ctrl.head = cmd.head
        d.ctrl[:] = ctrl.step(d, vx, wz)
        mujoco.mj_step(m, d)
        g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        if d.xpos[torso][2] < 0.196 or g[2] > -0.7:
            print(f"FELL at t={d.time:.1f}s during '{cmd.state}'")
            return
    if cmd.done:
        report(cmd, d.time)
    else:
        print("Ran out of time in state:", cmd.state)


def view():
    import mujoco.viewer
    ctrl, cmd = Walker(m), CourseCmd()
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = torso
        wall0 = time.time()
        while viewer.is_running() and not cmd.done:
            while d.time < time.time() - wall0 and not cmd.done:
                vx, wz = cmd.update(d)
                ctrl.head = cmd.head
                d.ctrl[:] = ctrl.step(d, vx, wz)
                mujoco.mj_step(m, d)
                if d.xpos[torso][2] < 0.196:
                    print(f"FELL at t={d.time:.1f}s")
                    return
            viewer.cam.distance = 0.7
            viewer.cam.azimuth = 140
            viewer.cam.elevation = -5
            viewer.sync()
            time.sleep(0.004)
        if cmd.done:
            report(cmd, d.time)


if __name__ == "__main__":
    view() if (len(sys.argv) > 1 and sys.argv[1] == "view") else headless()