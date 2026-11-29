import os, sys, time
import numpy as np
import mujoco
from walker import Walker

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, "..", "kit", "scene.xml")
TH = np.deg2rad(5.0)
X0 = 0.4
GOAL = {"slope": 2.0, "rough": 3.0}


def build(kind):
    spec = mujoco.MjSpec.from_file(SCENE)
    wb = spec.worldbody
    if kind == "slope":
        L, t = 2.0, 0.05      # half length (ramp is 4 m long), half thickness
        g = wb.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [L, 0.6, t]
        g.pos = [X0 + L * np.cos(TH) + t * np.sin(TH), 0.0, L * np.sin(TH) - t * np.cos(TH)]
        g.quat = [np.cos(TH / 2), 0.0, -np.sin(TH / 2), 0.0]
        g.rgba = [0.8, 0.6, 0.3, 1.0]
    elif kind == "rough":
        rng = np.random.default_rng(0)
        for ix in range(25):
            for iy in range(7):
                if rng.random() < 0.7:
                    h = float(rng.uniform(0.004, 0.015))
                    g = wb.add_geom()
                    g.type = mujoco.mjtGeom.mjGEOM_BOX
                    g.size = [0.06, 0.06, h / 2]
                    g.pos = [0.3 + 0.15 * ix, -0.45 + 0.15 * iy, h / 2]
                    g.rgba = [0.5, 0.5, 0.55, 1.0]
    return spec.compile()


def ground_z(kind, x):
    return max(0.0, (x - X0)) * np.tan(TH) if kind == "slope" else 0.0


class Trial:
    def __init__(self, model, kind, params, vx=0.10, t_max=60.0):
        self.m, self.kind, self.vx, self.t_max = model, kind, vx, t_max
        self.goal = GOAL[kind]
        self.c = Walker(model, **params)
        self.torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "body_link")
        self.o = dict(fell=False, t_goal=None, dx=0.0, drift=0.0)
        self.started, self.tc, self.x0, self.y0 = False, 0.0, 0.0, 0.0

    def step(self, d):
        """advance one physics step; returns the result dict when finished, else None"""
        t, tor = d.time, self.torso
        if not self.started and t >= 2.0:
            self.started, self.tc = True, t
            self.x0, self.y0 = float(d.xpos[tor][0]), float(d.xpos[tor][1])
        R = d.xmat[tor].reshape(3, 3)
        wz = float(np.clip(-1.5 * np.arctan2(R[1, 0], R[0, 0]), -0.25, 0.25)) if self.started else 0.0
        d.ctrl[:] = self.c.step(d, self.vx if self.started else 0.0, wz)
        mujoco.mj_step(self.m, d)
        g = R.T @ np.array([0.0, 0.0, -1.0])
        x = float(d.xpos[tor][0])
        if d.xpos[tor][2] - ground_z(self.kind, x) < 0.196 or g[2] > -0.7:
            self.o["fell"] = True
            return self.o
        if self.started:
            dx = x - self.x0
            self.o["dx"] = max(self.o["dx"], dx)
            self.o["drift"] = max(self.o["drift"], abs(float(d.xpos[tor][1]) - self.y0))
            if dx >= self.goal:
                self.o["t_goal"] = t - self.tc
                return self.o
            if t - self.tc > self.t_max:
                return self.o
        return None


def run_headless(model, kind, params, vx=0.10):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    tr = Trial(model, kind, params, vx)
    while True:
        r = tr.step(d)
        if r is not None:
            return r


def show(kind, params=None):
    import mujoco.viewer
    model = build(kind)
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    tr = Trial(model, kind, params or {})
    torso = tr.torso
    res = None
    with mujoco.viewer.launch_passive(model, d) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = torso
        wall0 = time.time()
        while viewer.is_running() and res is None:
            while d.time < time.time() - wall0 and res is None:
                res = tr.step(d)
            viewer.cam.distance = 1.8
            viewer.cam.azimuth = 145       # side view; try 90 for front
            viewer.cam.elevation = -5
            viewer.sync()
            time.sleep(0.004)
    print(report(kind, res))


def report(kind, o):
    if o is None:
        return "window closed before the end"
    if o["fell"]:
        return f"{kind}: FELL after {o['dx']:.2f} m"
    if o["t_goal"] is None:
        return f"{kind}: TIMEOUT, reached only {o['dx']:.2f} m"
    ok = o["t_goal"] <= 60
    return f"{kind}: {'PASS' if ok else 'FAIL'}  {o['dx']:.1f} m in {o['t_goal']:.1f}s (limit 60 s), sideways drift {o['drift']:.2f} m"


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "slope"
    if len(sys.argv) > 2 and sys.argv[2] == "view":
        show(kind)
    else:
        print(report(kind, run_headless(build(kind), kind, {})))