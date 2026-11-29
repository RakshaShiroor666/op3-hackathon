# import numpy as np
# import mujoco
# from op3_ctrl import Controller, LEG_L, LEG_R

# # sweep_walk.py prints a ready-to-paste line to replace this one
# WALK_DEFAULTS = dict(T=1.000, k_v=1.060, lift_h=0.016, x_off=-0.006, sway=0.144, sway_lead=0.049, fb=0.530, xdir=1.000, t_gate=1.500)


# class Walker(Controller):
#     def __init__(self, model, **params):
#         self.w = dict(WALK_DEFAULTS)
#         for k in list(params):
#             if k in WALK_DEFAULTS:
#                 self.w[k] = params.pop(k)
#         self.geom = None
#         super().__init__(model, **params)

#     def reset(self):
#         super().reset()
#         self.phase = 0.0   # 0..1 through one full gait cycle
#         self.amp = 0.0     # current step length (m)
#         self.gate = 0.0    # 0 = standing, 1 = fully walking

#     def _init_geom(self, d):
#         J = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
#         hip = d.xanchor[J("l_hip_pitch")]
#         kn = d.xanchor[J("l_knee")]
#         an = d.xanchor[J("l_ank_pitch")]
#         L1 = float(np.linalg.norm(kn - hip))
#         L2 = float(np.linalg.norm(an - kn))
#         a0 = -self.p["ofs_hip"]            # thigh angle of the standing pose
#         k0 = self.p["ofs_knee"]            # knee bend of the standing pose
#         s0 = a0 - k0
#         x0 = L1 * np.sin(a0) + L2 * np.sin(s0)
#         z0 = L1 * np.cos(a0) + L2 * np.cos(s0)
#         self.geom = (L1, L2, x0, z0)

#     def _ik(self, x, zd):
#         """foot at x (forward) and zd (down) from the hip -> thigh angle, knee bend"""
#         L1, L2 = self.geom[0], self.geom[1]
#         r = float(np.hypot(x, zd))
#         r = min(r, 0.995 * (L1 + L2))
#         r = max(r, abs(L1 - L2) + 1e-3)
#         k = np.pi - np.arccos(np.clip((L1 * L1 + L2 * L2 - r * r) / (2 * L1 * L2), -1, 1))
#         alpha = np.arctan2(x, zd)
#         beta = np.arccos(np.clip((L1 * L1 + r * r - L2 * L2) / (2 * L1 * r), -1, 1))
#         return alpha + beta, k

#     def step(self, d, vx=0.0):
#         if self.axis_sign is None:
#             self._detect_axes(d)
#         if self.geom is None:
#             self._init_geom(d)
#         p, w, ax = self.p, self.w, self.axis_sign
#         dt = self.m.opt.timestep
#         x0, z0 = self.geom[2], self.geom[3]

#         # step length follows the command smoothly; gate fades walking in and out
#         target = w["k_v"] * vx * w["T"] / 2.0
#         self.amp += float(np.clip(target - self.amp, -0.05 * dt, 0.05 * dt))
#         active = vx > 1e-6 or self.amp > 1e-4
#         if active:
#             self.gate = min(1.0, self.gate + dt / w["t_gate"])
#         else:
#             self.gate = max(0.0, self.gate - dt / w["t_gate"])
#         if self.gate > 0.0:
#             self.phase = (self.phase + dt / w["T"]) % 1.0

#         # balance feedback (same as L1)
#         R = d.xmat[self.torso].reshape(3, 3)
#         g = R.T @ np.array([0.0, 0.0, -1.0])
#         u = w["fb"] * (p["kp"] * g[0] + p["kd"] * d.qvel[4])
#         ur = p["roll_sign"] * (p["kp_roll"] * g[1] + p["kd_roll"] * d.qvel[3])

#         # sideways sway toward the planted foot (left swings first)
#         sw = p["shift_sign"] * w["sway"] * self.gate * np.sin(2 * np.pi * (self.phase + w["sway_lead"]))

#         ctrl = np.zeros(20)
#         for s, L, off in (("l", LEG_L, 0.0), ("r", LEG_R, 0.5)):
#             ph = (self.phase + off) % 1.0
#             if ph < 0.5:                      # swing: foot goes back -> front, lifted
#                 sp = ph / 0.5
#                 xs = -0.5 + 0.5 * (1 - np.cos(np.pi * sp))
#                 lift = np.sin(np.pi * sp)
#             else:                             # stance: foot slides front -> back on the ground
#                 sp = (ph - 0.5) / 0.5
#                 xs = 0.5 - sp
#                 lift = 0.0
#             x_t = x0 + w["x_off"] + w["xdir"] * self.amp * xs
#             zd = z0 - w["lift_h"] * self.gate * lift
#             a1, k = self._ik(x_t, zd)
#             wt = 1.0 - self.gate * lift       # fade feedback on the raised leg
#             ctrl[L["hip"]] = (-a1 + wt * p["hip_sign"] * p["hip_ratio"] * u) * ax[s + "_hip_pitch"]
#             ctrl[L["knee"]] = k * ax[s + "_knee"]
#             ctrl[L["ank"]] = ((a1 - k) + wt * p["sign"] * u) * ax[s + "_ank_pitch"]
#             ctrl[L["roll"]] = sw * ax[s + "_hip_roll"]
#             ctrl[L["ankr"]] = (-sw + wt * ur) * ax[s + "_ank_roll"]
#         return np.clip(ctrl, -3.0, 3.0)
# import numpy as np
# import mujoco
# from op3_ctrl import Controller, LEG_L, LEG_R

# # keep the line that sweep_walk.py gave you for L2 here:
# WALK_DEFAULTS = dict(T=0.890, k_v=0.802, lift_h=0.016, x_off=-0.004, sway=0.118,
#                      sway_lead=0.043, fb=0.629, xdir=1.000, t_gate=1.500)
# TURN_DEFAULTS = dict(turn_k=0.816, turn_sign=1.0)   # sweep_l3.py turn fills this
# FAST_DEFAULTS = dict(T=0.400, k_v=2.778, lift_h=0.040, x_off=-0.012, sway=0.052, sway_lead=-0.031, fb=0.998, xdir=1.000)                            # sweep_l3.py c fills this
# SWITCH_V = 0.175


# class Walker(Controller):
#     def __init__(self, model, fast=None, **params):
#         self.w = {**TURN_DEFAULTS, **WALK_DEFAULTS}
#         self.fast = dict(FAST_DEFAULTS if fast is None else fast)
#         for k in list(params):
#             if k in self.w:
#                 self.w[k] = params.pop(k)
#         self.geom = None
#         super().__init__(model, **params)

#     def reset(self):
#         super().reset()
#         self.phase = 0.0
#         self.amp = 0.0
#         self.ya = 0.0      # half-step turning angle (rad)
#         self.gate = 0.0
#         self.head = 0.0

#     def _init_geom(self, d):
#         J = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
#         hip = d.xanchor[J("l_hip_pitch")]
#         kn = d.xanchor[J("l_knee")]
#         an = d.xanchor[J("l_ank_pitch")]
#         L1 = float(np.linalg.norm(kn - hip))
#         L2 = float(np.linalg.norm(an - kn))
#         a0 = -self.p["ofs_hip"]
#         k0 = self.p["ofs_knee"]
#         s0 = a0 - k0
#         x0 = L1 * np.sin(a0) + L2 * np.sin(s0)
#         z0 = L1 * np.cos(a0) + L2 * np.cos(s0)
#         self.geom = (L1, L2, x0, z0)
#         self.yaw_ax = {s: (1.0 if d.xaxis[J(f"{s}_hip_yaw")][2] >= 0 else -1.0)
#                        for s in ("l", "r")}

#     def _ik(self, x, zd):
#         L1, L2 = self.geom[0], self.geom[1]
#         r = float(np.hypot(x, zd))
#         r = min(r, 0.995 * (L1 + L2))
#         r = max(r, abs(L1 - L2) + 1e-3)
#         k = np.pi - np.arccos(np.clip((L1 * L1 + L2 * L2 - r * r) / (2 * L1 * L2), -1, 1))
#         alpha = np.arctan2(x, zd)
#         beta = np.arccos(np.clip((L1 * L1 + r * r - L2 * L2) / (2 * L1 * r), -1, 1))
#         return alpha + beta, k

#     def step(self, d, vx=0.0, wz=0.0):
#         """vx: forward speed command (m/s), wz: turn rate command (rad/s, + = left)"""
#         if self.axis_sign is None:
#             self._detect_axes(d)
#         if self.geom is None:
#             self._init_geom(d)
#         p, ax = self.p, self.axis_sign
#         w = {**self.w, **self.fast} if vx > SWITCH_V else self.w
#         dt = self.m.opt.timestep
#         x0, z0 = self.geom[2], self.geom[3]

#         target = w["k_v"] * vx * w["T"] / 2.0
#         self.amp += float(np.clip(target - self.amp, -0.05 * dt, 0.05 * dt))
#         tya = self.w["turn_k"] * wz * w["T"] / 2.0
#         self.ya += float(np.clip(tya - self.ya, -0.5 * dt, 0.5 * dt))
#         active = vx > 1e-6 or self.amp > 1e-4 or abs(wz) > 1e-6 or abs(self.ya) > 1e-4
#         if active:
#             self.gate = min(1.0, self.gate + dt / w["t_gate"])
#         else:
#             self.gate = max(0.0, self.gate - dt / w["t_gate"])
#         if self.gate > 0.0:
#             self.phase = (self.phase + dt / w["T"]) % 1.0

#         R = d.xmat[self.torso].reshape(3, 3)
#         g = R.T @ np.array([0.0, 0.0, -1.0])
#         u = w["fb"] * (p["kp"] * g[0] + p["kd"] * d.qvel[4])
#         ur = p["roll_sign"] * (p["kp_roll"] * g[1] + p["kd_roll"] * d.qvel[3])
#         sw = p["shift_sign"] * w["sway"] * self.gate * np.sin(2 * np.pi * (self.phase + w["sway_lead"]))

#         ctrl = np.zeros(20)
#         for s, L, off in (("l", LEG_L, 0.0), ("r", LEG_R, 0.5)):
#             ph = (self.phase + off) % 1.0
#             if ph < 0.5:
#                 sp = ph / 0.5
#                 xs = -0.5 + 0.5 * (1 - np.cos(np.pi * sp))
#                 lift = np.sin(np.pi * sp)
#             else:
#                 sp = (ph - 0.5) / 0.5
#                 xs = 0.5 - sp
#                 lift = 0.0
#             x_t = x0 + w["x_off"] + w["xdir"] * self.amp * xs
#             zd = z0 - w["lift_h"] * self.gate * lift
#             a1, k = self._ik(x_t, zd)
#             wt = 1.0 - self.gate * lift
#             ctrl[L["hip"]] = (-a1 + wt * p["hip_sign"] * p["hip_ratio"] * u) * ax[s + "_hip_pitch"]
#             ctrl[L["knee"]] = k * ax[s + "_knee"]
#             ctrl[L["ank"]] = ((a1 - k) + wt * p["sign"] * u) * ax[s + "_ank_pitch"]
#             ctrl[L["roll"]] = sw * ax[s + "_hip_roll"]
#             ctrl[L["ankr"]] = (-sw + wt * ur) * ax[s + "_ank_roll"]
#             ctrl[L["yaw"]] = self.w["turn_sign"] * self.ya * 2.0 * xs * self.yaw_ax[s]
#             ctrl[0] = self.head          # head_pan
#         return np.clip(ctrl, -3.0, 3.0)

import numpy as np
import mujoco
from op3_ctrl import Controller, LEG_L, LEG_R

# gait that passed L3 a, b, c together (seed 3 from opt_l3b.py)
WALK_DEFAULTS = dict(T=0.890, k_v=0.802, lift_h=0.016, x_off=-0.004, sway=0.118,
                     sway_lead=0.043, fb=0.629, xdir=1.000, t_gate=1.500)
TURN_DEFAULTS = dict(turn_k=0.816, turn_sign=1.0)
FAST_DEFAULTS = dict(T=0.400, k_v=2.778, lift_h=0.040, x_off=-0.012, sway=0.052,
                     sway_lead=-0.031, fb=0.998, xdir=1.000)
SWITCH_V = 0.175


class Walker(Controller):
    def __init__(self, model, fast=None, **params):
        self.w = {**TURN_DEFAULTS, **WALK_DEFAULTS}
        self.fast = dict(FAST_DEFAULTS if fast is None else fast)
        for k in list(params):
            if k in self.w:
                self.w[k] = params.pop(k)
        self.geom = None
        super().__init__(model, **params)

    def reset(self):
        super().reset()
        self.phase = 0.0
        self.amp = 0.0
        self.ya = 0.0      # half-step turning angle (rad)
        self.gate = 0.0
        self.head = 0.0    # head pan angle (rad)

    def _init_geom(self, d):
        J = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
        hip = d.xanchor[J("l_hip_pitch")]
        kn = d.xanchor[J("l_knee")]
        an = d.xanchor[J("l_ank_pitch")]
        L1 = float(np.linalg.norm(kn - hip))
        L2 = float(np.linalg.norm(an - kn))
        a0 = -self.p["ofs_hip"]
        k0 = self.p["ofs_knee"]
        s0 = a0 - k0
        x0 = L1 * np.sin(a0) + L2 * np.sin(s0)
        z0 = L1 * np.cos(a0) + L2 * np.cos(s0)
        self.geom = (L1, L2, x0, z0)
        self.yaw_ax = {s: (1.0 if d.xaxis[J(f"{s}_hip_yaw")][2] >= 0 else -1.0)
                       for s in ("l", "r")}

    def _ik(self, x, zd):
        L1, L2 = self.geom[0], self.geom[1]
        r = float(np.hypot(x, zd))
        r = min(r, 0.995 * (L1 + L2))
        r = max(r, abs(L1 - L2) + 1e-3)
        k = np.pi - np.arccos(np.clip((L1 * L1 + L2 * L2 - r * r) / (2 * L1 * L2), -1, 1))
        alpha = np.arctan2(x, zd)
        beta = np.arccos(np.clip((L1 * L1 + r * r - L2 * L2) / (2 * L1 * r), -1, 1))
        return alpha + beta, k

    def step(self, d, vx=0.0, wz=0.0):
        """vx: forward speed command (m/s), wz: turn rate command (rad/s, + = left)"""
        if self.axis_sign is None:
            self._detect_axes(d)
        if self.geom is None:
            self._init_geom(d)
        p, ax = self.p, self.axis_sign
        w = {**self.w, **self.fast} if vx > SWITCH_V else self.w
        dt = self.m.opt.timestep
        x0, z0 = self.geom[2], self.geom[3]

        target = w["k_v"] * vx * w["T"] / 2.0
        self.amp += float(np.clip(target - self.amp, -0.05 * dt, 0.05 * dt))
        tya = self.w["turn_k"] * wz * w["T"] / 2.0
        self.ya += float(np.clip(tya - self.ya, -0.5 * dt, 0.5 * dt))
        active = vx > 1e-6 or self.amp > 1e-4 or abs(wz) > 1e-6 or abs(self.ya) > 1e-4
        if active:
            self.gate = min(1.0, self.gate + dt / w["t_gate"])
        else:
            self.gate = max(0.0, self.gate - dt / w["t_gate"])
        if self.gate > 0.0:
            self.phase = (self.phase + dt / w["T"]) % 1.0

        R = d.xmat[self.torso].reshape(3, 3)
        g = R.T @ np.array([0.0, 0.0, -1.0])
        u = w["fb"] * (p["kp"] * g[0] + p["kd"] * d.qvel[4])
        ur = p["roll_sign"] * (p["kp_roll"] * g[1] + p["kd_roll"] * d.qvel[3])
        sw = p["shift_sign"] * w["sway"] * self.gate * np.sin(2 * np.pi * (self.phase + w["sway_lead"]))

        ctrl = np.zeros(20)
        for s, L, off in (("l", LEG_L, 0.0), ("r", LEG_R, 0.5)):
            ph = (self.phase + off) % 1.0
            if ph < 0.5:
                sp = ph / 0.5
                xs = -0.5 + 0.5 * (1 - np.cos(np.pi * sp))
                lift = np.sin(np.pi * sp)
            else:
                sp = (ph - 0.5) / 0.5
                xs = 0.5 - sp
                lift = 0.0
            x_t = x0 + w["x_off"] + w["xdir"] * self.amp * xs
            zd = z0 - w["lift_h"] * self.gate * lift
            a1, k = self._ik(x_t, zd)
            wt = 1.0 - self.gate * lift
            ctrl[L["hip"]] = (-a1 + wt * p["hip_sign"] * p["hip_ratio"] * u) * ax[s + "_hip_pitch"]
            ctrl[L["knee"]] = k * ax[s + "_knee"]
            ctrl[L["ank"]] = ((a1 - k) + wt * p["sign"] * u) * ax[s + "_ank_pitch"]
            ctrl[L["roll"]] = sw * ax[s + "_hip_roll"]
            ctrl[L["ankr"]] = (-sw + wt * ur) * ax[s + "_ank_roll"]
            ctrl[L["yaw"]] = self.w["turn_sign"] * self.ya * 2.0 * xs * self.yaw_ax[s]
        ctrl[0] = self.head          # head_pan (outside the leg loop)
        return np.clip(ctrl, -3.0, 3.0)