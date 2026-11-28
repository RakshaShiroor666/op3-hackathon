import os, time
import numpy as np
import mujoco
import mujoco.viewer
from walker import Walker
from course import CourseCmd

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
d = mujoco.MjData(m)
torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_link")
mass = float(np.sum(m.body_mass))


def yaw_of(dd):
    R = dd.xmat[torso].reshape(3, 3)
    return float(np.arctan2(R[1, 0], R[0, 0]))


class Course:
    label = "L3(a) command course (limit 90 s, within 0.3 m)"

    def __init__(self):
        self.c = CourseCmd()

    @property
    def done(self):
        return self.c.done

    def update(self, dd):
        vx, wz = self.c.update(dd)
        return vx, wz, 0.0

    def result(self, dd):
        total = dd.time - self.c.t0
        ok = self.c.err <= 0.25 and total <= 85
        return ok, f"{total:.1f}s, {self.c.err:.2f} m from target"


class Straight:
    def __init__(self, label, vx, limit, push=0.0):
        self.label, self.vx, self.limit, self.push = label, vx, limit, push
        self.started, self.done = False, False
        self.tc = self.x0 = self.y0 = 0.0
        self.t_goal, self.drift = None, 0.0

    def update(self, dd):
        t = dd.time
        x, y = float(dd.xpos[torso][0]), float(dd.xpos[torso][1])
        if not self.started:
            if t >= 2.0:
                self.started, self.tc, self.x0, self.y0 = True, t, x, y
                print(f"t={t:5.1f}s  start walking at {self.vx} m/s")
            return 0.0, 0.0, 0.0
        self.drift = max(self.drift, abs(y - self.y0))
        if x - self.x0 >= 3.0:
            self.t_goal, self.done = t - self.tc, True
            return 0.0, 0.0, 0.0
        fy = 0.0
        if self.push > 0:
            n = int((t - self.tc) // 4.0)
            if n >= 1 and (t - self.tc - 4.0 * n) < 0.1:
                fy = (1.0 if n % 2 else -1.0) * mass * self.push / 0.1
        wz = float(np.clip(-1.5 * yaw_of(dd), -0.25, 0.25))
        return self.vx, wz, fy

    def result(self, dd):
        ok = self.t_goal is not None and self.t_goal <= self.limit
        return ok, f"3 m in {self.t_goal:.1f}s (limit {self.limit:.0f}s), sideways drift {self.drift:.2f} m"


def make_tests():
    return [Course(),
            Straight("L3(b) 3 m with sideways pushes 0.2 m/s every 4 s (limit 60 s)", 0.10, 60.0, push=0.2),
            Straight("L3(c) 3 m at 0.25 m/s (limit 20 s)", 0.25, 20.0)]


def fresh():
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    return Walker(m)


tests = make_tests()
idx, summary = 0, []
ctrl = fresh()
print("=== " + tests[0].label)
last_push_t = -10.0
next_print = 0.0

with mujoco.viewer.launch_passive(m, d) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = torso
    wall0 = time.time()
    while viewer.is_running() and idx < len(tests):
        while d.time < time.time() - wall0 and idx < len(tests):
            test = tests[idx]
            vx, wz, fy = test.update(d)
            d.xfrc_applied[torso][1] = fy
            d.ctrl[:] = ctrl.step(d, vx, wz)
            mujoco.mj_step(m, d)
            if fy != 0.0 and d.time - last_push_t > 1.0:
                last_push_t = d.time
                print(f"t={d.time:5.1f}s  SIDE PUSH")
            g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
            fell = d.xpos[torso][2] < 0.196 or g[2] > -0.7
            finished = test.done and (not isinstance(test, Course) or True)
            if fell or finished or d.time > 130:
                if fell:
                    ok, msg = False, f"FELL at t={d.time:.1f}s"
                elif finished:
                    ok, msg = test.result(d)
                else:
                    ok, msg = False, "ran out of time"
                print(f"--> {'PASS' if ok else 'FAIL'}: {msg}\n")
                summary.append((test.label, ok))
                idx += 1
                if idx < len(tests):
                    ctrl = fresh()
                    last_push_t = -10.0
                    wall0 = time.time()
                    print("=== " + tests[idx].label)
                break
        viewer.cam.distance = 1.6
        viewer.cam.azimuth = 140
        viewer.cam.elevation = -35
        viewer.sync()
        time.sleep(0.004)

print("========== L3 SUMMARY ==========")
for label, ok in summary:
    print(("PASS  " if ok else "FAIL  ") + label)