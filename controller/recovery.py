import os, sys, time
import numpy as np
import mujoco
from walker import Walker

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "kit", "scene.xml"))
torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "body_link")
mass = float(np.sum(m.body_mass))

REC = dict(k=1.657, c=0.270, thresh=0.12, amax=0.204, T=0.347, lift=0.026, settle=0.884)


class Recovering(Walker):
    def __init__(self, model, rec=None, **params):
        self.rec = {**REC, **(rec or {})}
        super().__init__(model, **params)
        self.w0 = {k: self.w[k] for k in ("T", "lift_h", "t_gate")}

    def reset(self):
        super().reset()
        self.stepping = False
        self.t_calm = 0.0

    def _stop(self):
        self.stepping = False
        self.w.update(self.w0)
        self.amp = 0.0

    def step(self, d, vx=0.0, wz=0.0):
        r = self.rec
        R = d.xmat[self.torso].reshape(3, 3)
        lean = float((R.T @ np.array([0.0, 0.0, -1.0]))[0])
        err = lean + r["c"] * float(d.qvel[4])
        dt = self.m.opt.timestep
        if abs(vx) < 1e-6 and abs(wz) < 1e-6:
            if not self.stepping and abs(err) > r["thresh"]:
                self.stepping, self.t_calm = True, 0.0
                self.phase, self.gate = 0.0, 1.0        # swing a foot immediately
            if self.stepping:
                self.w["T"], self.w["lift_h"], self.w["t_gate"] = r["T"], r["lift"], 0.3
                target = float(np.clip(r["k"] * err, -r["amax"], r["amax"]))
                self.amp += float(np.clip(target - self.amp, -3.0 * dt, 3.0 * dt))
                self.gate = 1.0
                if abs(err) < r["thresh"] * 0.5:
                    self.t_calm += dt
                    if self.t_calm > r["settle"]:
                        self._stop()
                        return super().step(d, 0.0, 0.0)
                else:
                    self.t_calm = 0.0
                return super().step(d, 1e-3, 0.0)
        return super().step(d, vx, wz)


def survives(dv, sgn, t_push=3.0, rec=None):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    c = Recovering(m, rec=rec)
    while d.time < t_push + 10.0:
        f = sgn * mass * dv / 0.1 if t_push <= d.time < t_push + 0.1 else 0.0
        d.xfrc_applied[torso][0] = f
        d.ctrl[:] = c.step(d, 0.0, 0.0)
        mujoco.mj_step(m, d)
        g = d.xmat[torso].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        if d.xpos[torso][2] < 0.196 or g[2] > -0.7:
            return False
    return True


def score(rec):
    s = 0.0
    for dv, wgt in ((0.55, 0.25), (0.7, 1.0)):
        for sgn in (1, -1):
            for tp in (3.0, 3.3):
                s += wgt * survives(dv, sgn, tp, rec)
    return s          # 5.0 = every case at 0.55 and 0.7 passes


def sample(rng):
    return dict(k=float(rng.uniform(0.5, 4.0)), c=float(rng.uniform(0.0, 0.3)),
                thresh=float(rng.uniform(0.02, 0.08)), amax=float(rng.uniform(0.08, 0.22)),
                T=float(rng.uniform(0.28, 0.60)), lift=float(rng.uniform(0.015, 0.045)),
                settle=float(rng.uniform(0.5, 1.5)))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    if mode == "test":
        for dv in (0.4, 0.5, 0.6, 0.7, 0.8):
            f = all(survives(dv, 1, t) for t in (3.0, 3.3))
            b = all(survives(dv, -1, t) for t in (3.0, 3.3))
            print(f"dv={dv:.1f}  forward: {'OK  ' if f else 'FALL'}  backward: {'OK  ' if b else 'FALL'}")
    else:
        rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
        t0, best, n = time.time(), (-1.0, None), 0
        while time.time() - t0 < 900 and best[0] < 5.0:
            if best[1] is not None and n > 40 and rng.random() < 0.7:
                rec = dict(best[1])
                for k, v in sample(rng).items():
                    rec[k] = rec[k] + 0.15 * (v - rec[k])
            else:
                rec = sample(rng)
            n += 1
            s = score(rec)
            print(".", end="", flush=True)
            if s > best[0]:
                best = (s, rec)
                print(f"\nscore {s:.2f}/5  {({k: round(v, 3) for k, v in rec.items()})}")
        print("\nBEST:", best[0], "/ 5")
        print("REC = dict(" + ", ".join(f"{k}={v:.3f}" for k, v in best[1].items()) + ")")