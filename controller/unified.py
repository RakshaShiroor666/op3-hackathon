import os
import numpy as np
import mujoco
from op3_ctrl import Controller
from walker import Walker


class Unified(Walker):
    def step(self, d, vx=0.0, wz=0.0, cmd=0):
        """vx: forward m/s, wz: turn rad/s, cmd: 0 stand, 1 lift left foot, 2 lift right foot"""
        standing = (abs(vx) < 1e-6 and abs(wz) < 1e-6 and self.gate <= 1e-6
                    and abs(self.amp) < 1e-4 and abs(self.ya) < 1e-4)
        if standing or cmd in (1, 2):
            return Controller.step(self, d, cmd)   # the verified L1 behaviour
        return Walker.step(self, d, vx, wz)


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
    B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    torso, LF, RF = B("body_link"), B("l_ank_roll_link"), B("r_ank_roll_link")
    mass = float(np.sum(m.body_mass))
    for t_f, t_b in ((4.0, 8.0), (3.6, 7.7), (4.4, 8.4)):
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        c = Unified(m)
        zref, minL, minR, ok = None, 9.0, 9.0, True
        while d.time < 31.0:
            t = d.time
            f = 0.0
            if t_f <= t < t_f + 0.1:
                f = mass * 0.4 / 0.1
            elif t_b <= t < t_b + 0.1:
                f = -mass * 0.4 / 0.1
            d.xfrc_applied[torso][0] = f
            cmd = 1 if 12.0 <= t < 19.5 else 2 if 21.0 <= t < 28.5 else 0
            d.ctrl[:] = c.step(d, 0.0, 0.0, cmd)
            mujoco.mj_step(m, d)
            g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
            if d.xpos[torso][2] < 0.196 or g[2] > -0.7:
                ok = False
                break
            if zref is None and t >= 3.5:
                zref = (d.xpos[LF][2], d.xpos[RF][2])
            if zref:
                if 14.0 <= t <= 19.0:
                    minL = min(minL, d.xpos[LF][2] - zref[0] if d.xmat[LF][8] > 0.9 else -1.0)
                if 23.0 <= t <= 28.0:
                    minR = min(minR, d.xpos[RF][2] - zref[1] if d.xmat[RF][8] > 0.9 else -1.0)
        passed = ok and minL >= 0.03 and minR >= 0.03
        print(f"pushes at {t_f}/{t_b}: {'PASS' if passed else 'FAIL'}  fell={not ok}  lift L={100*minL:.1f} cm  R={100*minR:.1f} cm")