# OP3 Humanoid Walking in MuJoCo (NeuroTech & Robotics Hackathon 2026, Track 2, Theme 1)

A model-based controller (no reinforcement learning) that makes the Robotis OP3 humanoid stand, balance, lift its feet, walk, turn and take pushes in MuJoCo.

IMPORTANT HONESTY NOTE: every test below is OUR OWN reconstruction of the problem statement (the pushes, courses, slope and bumps were written by us). They have NOT been run with the organizers' official test script. Results on the official script may differ.

---

## 1. What is in this folder

```
op3_hackathon/
  kit/                 robot model and scenes (do not edit)
  controller/
    op3_ctrl.py        Level 1 controller: standing balance + foot lift
    walker.py          walking, turning and fast walking (extends op3_ctrl.py)
    unified.py         one class: stands/lifts like L1, walks like Walker
    l1_demo.py         watch Level 1 (pushes + foot lifts)
    walk_demo.py       watch Level 2 (walk 3 m, then stand still)
    course.py          Level 3(a) command course
    l3_demo.py         Level 3 (a), (b), (c) with PASS/FAIL summary
    terrain.py         Level 4 slope and rough-ground tests
    push_view.py       watch standing pushes (Level 4(c) attempt)
    l4c_check.py       headless standing-push check
    find_limit.py      measures the strongest push survived
    sweep*.py, opt_*.py   automatic tuning scripts (see section 6)
    recovery.py        recovery-step experiment (did NOT work, not used)
  explore.py           prints the robot's joints and actuators
  logs/                saved test outputs
```

## 2. Setup (Windows, VS Code)

1. Install Python 3.11 or newer (3.12 was used).
2. Open the folder in VS Code. Open a terminal (Ctrl + `).
3. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
   You should see `(venv)` at the start of the line. If PowerShell blocks scripts, run once:
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
4. Install the libraries:
   ```
   pip install mujoco==4.0.1 numpy scipy
   ```
   (On Python 3.9-3.10 use `mujoco==3.3.7`.)
5. Check it works: `python -c "import mujoco; print(mujoco.__version__)"`

Always run commands from the main folder (`op3_hackathon`), not from inside `controller`.

## 3. How to run each level

Each command opens a MuJoCo window. Close the window before starting the next one. Do not click or drag the robot during a test (that adds extra force).

| Level | Command | What you will see |
|---|---|---|
| L1 | `python controller\l1_demo.py` | Forward push at 4 s, backward push at 8 s (0.4 m/s), left foot up at 12 s, right foot up at 21 s |
| L1 (no window) | `python controller\unified.py` | Three PASS/FAIL lines with slightly shifted push times |
| L2 | `python controller\walk_demo.py` (keep `VX = 0.10` in the file) | Walks 3 m, then stands still |
| L3(a) | `python controller\l3_demo.py a` or `python controller\course.py view` | 2 m forward, turn 90 degrees left on the spot, 1 m forward, stop |
| L3(b) | `python controller\l3_demo.py b` | Walks 3 m with a sideways push of 0.2 m/s every 4 s |
| L3(c) | `python controller\l3_demo.py c` | Walks 3 m at 0.25 m/s |
| L3 all | `python controller\l3_demo.py` | The three parts, then a PASS/FAIL summary (about 1.5 minutes, keep the window open) |
| L4(b) slope | `python controller\terrain.py slope view` | Walks 2 m up our own 5 degree ramp |
| L4(a) rough | `python controller\terrain.py rough view` | Walks over random bumps up to 1.5 cm |
| L4(c) push | `python controller\push_view.py` | Standing robot pushed forward and backward (set `DV` at the top) |

Without a window, `python controller\terrain.py slope` and `python controller\terrain.py rough` print a PASS/FAIL line.

To save a test's output as a log:
```
mkdir logs
python controller\l3_demo.py | Tee-Object logs\l3.txt
```

## 4. Results (our own reconstructed tests)

| Level | Result |
|---|---|
| L1 balance + foot lift | PASS at push = 0.4 m/s, also with push times shifted by about 0.4 s. Feet rise well above the 3 cm requirement. Margin on the backward push is thin. |
| L2 walk 3 m at 0.10 m/s | PASS in our test (3 m, small sideways drift, steps counted per foot, then stands still) |
| L3(a) command course | PASS (about 36 s, ends about 0.02 m from the target) |
| L3(b) sideways pushes | PASS (3 m in about 40 s) |
| L3(c) 0.25 m/s | PASS (3 m in about 10 s) |
| L4(b) 5 degree slope | PASS on our own ramp (2 m in about 24 s) |
| L4(a) rough ground | FAIL on our own bumpy terrain (falls after about 1.7 m). Not tested on the official scene. |
| L4(c) 0.7 m/s standing push | FAIL. With the push applied as mass x dv over 0.1 s, the standing robot falls at 0.7 m/s. Recovery-step attempts did not work. |

So Level 4 is claimed as ONE item (the slope).

## 5. How the controller works (simple explanation)

The OP3 has 20 joints and only accepts target angles. Our code sends 20 target angles every 2 ms.

1. **Standing pose.** The legs are slightly bent (small hip, knee and ankle offsets) so the feedback has room to move.
2. **Balance feedback (L1).** The code reads how far the torso leans forward/back and how fast it tilts. It adds a correction to the ankle and hip pitch joints to push the body back upright. A similar sideways (roll) correction is used when a foot is lifted.
3. **Foot lift (L1).** First both legs shift sideways so the body is over one foot, then the other leg bends (hip, knee, ankle) to raise the foot.
4. **Walking (L2).** Each foot follows a repeating path: swing forward in the air, then slide back on the ground, with the other foot half a cycle behind. Inverse kinematics (simple geometry using the link lengths read from the model) turns the foot position into leg angles. The body sways sideways over the planted foot. The balance feedback keeps running at reduced strength.
5. **Turning (L3).** The hip yaw joints rotate a little each step so the body turns on the spot. A heading controller keeps the robot straight or turns it to exactly 90 degrees.
6. **Fast walking (L3c).** Above 0.175 m/s the controller switches to a second set of gait numbers (faster steps, longer stride).
7. **Command course.** `course.py` reads the torso position and heading from the simulation and decides when to walk, turn and stop.
8. **Head.** The head pans left during the 90 degree turn (only for show, not required by any level).

## 6. How the numbers were tuned

Guessing numbers by hand did not work for balance, so we used simple random searches that run the simulation without a window and keep the best settings. Example: 1500 random combinations of gains and pose offsets were tried for the push test, and 24 survived both pushes (also with shifted timing). The same idea was used for the foot lift, walking, turning, fast walking and the sideways-push gait. For the final walking gait, a candidate only counted if it passed the sideways pushes, Level 2 AND the command course together.

Key numbers (all inside the code):
- Balance: kp 1.42, kd 0.23, hip ratio 0.24, pose offsets hip -0.088, knee 0.198, ankle -0.147 rad (`op3_ctrl.py`)
- Walking gait, turn and fast gait: top of `walker.py`

## 7. What still fails and why

- **0.7 m/s standing push (L4c):** the standing balance (ankle and hip feedback only) cannot catch such a push. A fast recovery step is needed. Our attempts used the slow walking gait and failed.
- **Rough ground (L4a):** the controller falls on our random bump field. Our terrain may be harsher than the official one.
- **Official kit:** not run. Push timing, how the push is applied, the controller interface (`step()` inputs) and the slope and rough scenes may differ from our reconstruction. A small adapter may be needed.
- **Thin L1 margin:** the backward push is close to the limit.
- A chat bug history to be aware of: an early test used a weakened push by mistake; all results above were rechecked with the correct force (mass x dv / 0.1 s).

## 8. Use of AI tools

A chat assistant (Claude, used in a chat window) explained the approach and drafted code. The team typed and ran the code, chose what to keep, and tuned it. No agentic tools were used.

## 9. Rules followed

- Robot model not edited. Control only through actuator inputs.
- No external forces on the robot except the test pushes. No pre-trained policies, no Playground or humanoid-gym code.
- Everything was written during the event; the git history shows the timeline.# Robotis OP3 Description (MJCF)

> [!IMPORTANT]
> Requires MuJoCo 2.2.2 or later.

## Changelog

See [CHANGELOG.md](./CHANGELOG.md) for a full history of changes.

## Overview

This package contains a simplified robot description (MJCF) of the [Robotis
OP3](https://emanual.robotis.com/docs/en/platform/op3/introduction/) developed
by [Robotis](https://robotis.com/). It is derived from the [publicly
available](https://github.com/ROBOTIS-GIT/ROBOTIS-OP3-Common/tree/master/op3_description/urdf)
URDF description.

<p float="left">
  <img src="op3.png" width="400">
</p>

## URDF → MJCF derivation steps

The meshes in `assets/simplified_convex` are simplified convex hulls of the
original STL meshes from Robotis. Filenames with suffix `_subN` (where `N` is a
number) represent meshes that have been decomposed into multiple parts before
convexification.

1. Load original STL files into [MeshLab](https://meshlab.net/).
2. If the mesh has protruding parts that are not well-captured by single
    convex hull, right-click on the loaded mesh layer and select
    **Split in Connected Components**, then flatten things back into component
    groupings as appropriate. (Note that the split will only work if the
    original STL contains disconnected components, rather than a single
    joined-up one.)
3. Filters -> Remeshing, Simplification and Reconstruction -> **Convex Hull**
4. Filters -> Remeshing, Simplification and Reconstruction -> **Simplification:
   Quadric Edge Collapse Decimation**
5. Adjust the target number of faces. For the OP3, around 300 faces seem to
   capture things fairly well.
6. The options **Preserve Boundary of the Mesh**, **Preserve Normal**,
   **Preserve Topology**, and **Planar Simplification** were enabled. These may
   or may not be necessary.

## License

This model is released under an [Apache-2.0 License](LICENSE).

