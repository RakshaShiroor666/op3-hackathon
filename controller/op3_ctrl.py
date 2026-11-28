import numpy as np
import mujoco

LEG_L = dict(yaw=8, roll=9, hip=10, knee=11, ank=12, ankr=13)
LEG_R = dict(yaw=14, roll=15, hip=16, knee=17, ank=18, ankr=19)

DEFAULTS = dict(sign=1.0, hip_sign=1.0, kp=1.423, kd=0.227, hip_ratio=0.238,
                ofs_hip=-0.088, ofs_knee=0.198, ofs_ank=-0.147)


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

    def _detect_axes(self, d):
        mujoco.mj_forward(self.m, d)
        names = {"l_ank": "l_ank_pitch", "r_ank": "r_ank_pitch",
                 "l_hip": "l_hip_pitch", "r_hip": "r_hip_pitch",
                 "l_knee": "l_knee", "r_knee": "r_knee"}
        self.axis_sign = {}
        for key, jn in names.items():
            jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            self.axis_sign[key] = 1.0 if d.xaxis[jid][1] >= 0 else -1.0
        p = self.p
        for s, L in (("l", LEG_L), ("r", LEG_R)):
            self.q_ref[L["hip"]] = p["ofs_hip"] * self.axis_sign[s + "_hip"]
            self.q_ref[L["knee"]] = p["ofs_knee"] * self.axis_sign[s + "_knee"]
            self.q_ref[L["ank"]] = p["ofs_ank"] * self.axis_sign[s + "_ank"]

    def step(self, d):
        if self.axis_sign is None:
            self._detect_axes(d)
        p = self.p
        R = d.xmat[self.torso].reshape(3, 3)
        g = R.T @ np.array([0.0, 0.0, -1.0])
        u = p["kp"] * g[0] + p["kd"] * d.qvel[4]
        u_ank = p["sign"] * u
        u_hip = p["hip_sign"] * p["hip_ratio"] * u
        ctrl = self.q_ref.copy()
        ctrl[LEG_L["ank"]] += u_ank * self.axis_sign["l_ank"]
        ctrl[LEG_R["ank"]] += u_ank * self.axis_sign["r_ank"]
        ctrl[LEG_L["hip"]] += u_hip * self.axis_sign["l_hip"]
        ctrl[LEG_R["hip"]] += u_hip * self.axis_sign["r_hip"]
        return np.clip(ctrl, -3.0, 3.0)