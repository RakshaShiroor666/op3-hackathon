from walker import WALK_DEFAULTS
from sweep_walk import run_l2, passes

p = dict(T=1.196, k_v=0.951, lift_h=0.012, x_off=-0.021, sway=0.117,
         sway_lead=0.11, fb=0.889, xdir=1.0)
o = run_l2({**WALK_DEFAULTS, **p})
print(o)
print("passes L2:", passes(o))