import numpy as np
import mujoco

LEG_L = dict(yaw=8, roll=9, hip=10, knee=11, ank=12, ankr=13)
LEG_R = dict(yaw=14, roll=15, hip=16, knee=17, ank=18, ankr=19)

# balance values = your passing result; lift values get filled by sweep3.py
DEFAULTS = dict(sign=1.0, hip_sign=1.0, kp=1.423, kd=0.227, hip_ratio=0.238,
                ofs_hip=-0.088, ofs_knee=0.198, ofs_ank=-0.147,
                shift_phi=0.165, shift_sign=1.0, lift_a=0.905, lift_dir=1.0,
                kp_roll=0.637, kd_roll=0.003, roll_sign=-1.0,
                t_shift=0.8, t_lift=0.5)


class Controller:
    def __init__(self, model, **params):
        self.m = model
        self.p = dict(DEFAULTS)
        self.p.update(params)
        self.torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "body_link")
        self.axis_sign = None
        self.reset()

    def reset(self):
        self.q_ref = np.zeros(20)
        self.a_shift = 0.0
        self.a_lift = 0.0
        self.side = 0          # 0 none, 1 lifting left, 2 lifting right

    def _detect_axes(self, d):
        mujoco.mj_forward(self.m, d)
        self.axis_sign = {}
        for s in ("l", "r"):
            for jn, comp in (("hip_pitch", 1), ("knee", 1), ("ank_pitch", 1),
                             ("hip_roll", 0), ("ank_roll", 0)):
                jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_{jn}")
                self.axis_sign[f"{s}_{jn}"] = 1.0 if d.xaxis[jid][comp] >= 0 else -1.0
        p = self.p
        for s, L in (("l", LEG_L), ("r", LEG_R)):
            self.q_ref[L["hip"]] = p["ofs_hip"] * self.axis_sign[s + "_hip_pitch"]
            self.q_ref[L["knee"]] = p["ofs_knee"] * self.axis_sign[s + "_knee"]
            self.q_ref[L["ank"]] = p["ofs_ank"] * self.axis_sign[s + "_ank_pitch"]

    def step(self, d, cmd=0):
        """cmd: 0 = just stand, 1 = lift left foot, 2 = lift right foot"""
        if self.axis_sign is None:
            self._detect_axes(d)
        p, ax = self.p, self.axis_sign
        dt = self.m.opt.timestep

        # ramps: shift first, then lift; reverse order when going back
        if cmd in (1, 2):
            self.side = cmd
            self.a_shift = min(1.0, self.a_shift + dt / p["t_shift"])
            if self.a_shift >= 1.0:
                self.a_lift = min(1.0, self.a_lift + dt / p["t_lift"])
        else:
            self.a_lift = max(0.0, self.a_lift - dt / p["t_lift"])
            if self.a_lift <= 0.0:
                self.a_shift = max(0.0, self.a_shift - dt / p["t_shift"])
                if self.a_shift <= 0.0:
                    self.side = 0
        s_shift = 0.5 * (1 - np.cos(np.pi * self.a_shift))
        s_lift = 0.5 * (1 - np.cos(np.pi * self.a_lift))

        R = d.xmat[self.torso].reshape(3, 3)
        g = R.T @ np.array([0.0, 0.0, -1.0])
        u = p["kp"] * g[0] + p["kd"] * d.qvel[4]          # pitch feedback
        ur = p["roll_sign"] * (p["kp_roll"] * g[1] + p["kd_roll"] * d.qvel[3])

        lifted = {1: "l", 2: "r"}.get(self.side, None)
        d_side = {1: 1.0, 2: -1.0}.get(self.side, 0.0)
        phi = p["shift_sign"] * d_side * p["shift_phi"] * s_shift
        a = p["lift_dir"] * p["lift_a"] * s_lift

        ctrl = self.q_ref.copy()
        for s, L in (("l", LEG_L), ("r", LEG_R)):
            w = (1.0 - s_lift) if s == lifted else 1.0     # fade feedback on the raised leg
            ctrl[L["ank"]] += w * p["sign"] * u * ax[s + "_ank_pitch"]
            ctrl[L["hip"]] += w * p["hip_sign"] * p["hip_ratio"] * u * ax[s + "_hip_pitch"]
            ctrl[L["roll"]] += phi * ax[s + "_hip_roll"]
            ctrl[L["ankr"]] += (-phi + w * ur) * ax[s + "_ank_roll"]
            if s == lifted:
                ctrl[L["hip"]] += -a * ax[s + "_hip_pitch"]
                ctrl[L["knee"]] += 2.0 * a * ax[s + "_knee"]
                ctrl[L["ank"]] += -a * ax[s + "_ank_pitch"]
        return np.clip(ctrl, -3.0, 3.0)