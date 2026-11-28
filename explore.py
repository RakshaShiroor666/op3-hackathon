import mujoco
import numpy as np

MODEL_PATH = "kit/scene.xml"

m = mujoco.MjModel.from_xml_path(MODEL_PATH)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)

def nm(obj, i):
    return mujoco.mj_id2name(m, obj, i) or "(unnamed)"

print("timestep:", m.opt.timestep)
print("nq, nv, nu:", m.nq, m.nv, m.nu)
print("total mass:", round(float(np.sum(m.body_mass)), 3))
print("keyframes:", m.nkey)
print("base position (x,y,z):", d.qpos[:3])

print("\n--- JOINTS ---")
for i in range(m.njnt):
    lo, hi = m.jnt_range[i]
    print(f"{i:2d} {nm(mujoco.mjtObj.mjOBJ_JOINT, i):20s} qposadr {m.jnt_qposadr[i]:2d} range [{lo:.2f}, {hi:.2f}]")

print("\n--- ACTUATORS ---")
for i in range(m.nu):
    lo, hi = m.actuator_ctrlrange[i]
    print(f"{i:2d} {nm(mujoco.mjtObj.mjOBJ_ACTUATOR, i):20s} ctrl [{lo:.2f}, {hi:.2f}] kp {m.actuator_gainprm[i][0]:.2f}")

print("\n--- BODIES ---")
for i in range(m.nbody):
    print(i, nm(mujoco.mjtObj.mjOBJ_BODY, i), round(float(m.body_mass[i]), 3))

print("\n--- SENSORS ---")
for i in range(m.nsensor):
    print(i, nm(mujoco.mjtObj.mjOBJ_SENSOR, i), "dim", m.sensor_dim[i])