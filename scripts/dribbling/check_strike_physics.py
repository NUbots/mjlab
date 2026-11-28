"""A heavy foot block driven at a fixed speed into a resting ball, at a downward
angle, with the ball contact settings from the K1 tasks. Ball exit speed vs
foot speed tells whether the contact model can launch a ball faster than a
real collision could (a real collision gives at most about (1 + e) x foot speed,
e = coefficient of restitution, ~1.6-1.8x)."""

import math

import mujoco
import numpy as np


def run(
  foot_speed,
  down_deg,
  ground_solref,
  foot_solref,
  ground_solimp=(0.85, 0.95, 0.001, 0.5, 2.0),
):
  R = 0.0785
  xml = f"""
<mujoco><option timestep="0.005" integrator="implicitfast"/>
<worldbody>
 <geom name="floor" type="plane" size="5 5 .1" friction="0.75 0.05 0.010" solref="{ground_solref[0]} {ground_solref[1]}" solimp="{" ".join(map(str, ground_solimp))}" priority="2"/>
 <body name="ball" pos="0 0 {R}"><freejoint/><geom name="ball" type="sphere" size="{R}" mass="0.29" condim="6" friction="0.75 0.05 0.010" priority="2" solref="{ground_solref[0]} {ground_solref[1]}" solimp="{" ".join(map(str, ground_solimp))}"/></body>
 <body name="foot" pos="-0.25 0 {R + 0.02}"><joint name="fx" type="slide" axis="1 0 0"/><joint name="fz" type="slide" axis="0 0 1"/>
  <geom name="foot" type="box" size="0.11 0.045 0.025" mass="3" contype="1" conaffinity="1"/></body>
</worldbody>
<contact><pair geom1="foot" geom2="ball" condim="3" friction="0.3 0.3 0.005 0.0001 0.0001" solref="{foot_solref[0]} {foot_solref[1]}"/><exclude body1="foot" body2="world"/></contact>
</mujoco>"""
  m = mujoco.MjModel.from_xml_string(xml)
  d = mujoco.MjData(m)
  a = math.radians(down_deg)
  vx, vz = foot_speed * math.cos(a), -foot_speed * math.sin(a)
  m.opt.gravity[:] = (0, 0, -9.81)
  peak = 0
  minz = 1
  for _i in range(400):
    d.qvel[m.jnt_dofadr[m.joint("fx").id]] = vx
    d.qvel[m.jnt_dofadr[m.joint("fz").id]] = vz
    mujoco.mj_step(m, d)
    bv = d.qvel[0:3]
    peak = max(peak, np.hypot(bv[0], bv[1]))
    minz = min(minz, d.qpos[2])
  return peak, R - minz


for label, g, f in (
  ("current (JOGA)", (0.055, 0.18), (0.02, 0.14)),
  ("stiffer, damped", (0.02, 0.5), (0.01, 0.5)),
  ("ground damped only", (0.055, 0.7), (0.02, 0.14)),
  ("foot damped only", (0.055, 0.18), (0.02, 0.7)),
):
  for down in (0, 20, 40):
    p, pen = run(3.0, down, g, f)
    print(
      f"RESULT {label:20s} foot 3.0 m/s at {down:2d} deg down: ball {p:5.2f} m/s ({p / 3.0:.2f}x foot), pressed {1000 * pen:4.1f} mm"
    )
print("SWEEP")
for z in (0.14, 0.25, 0.35, 0.45, 0.55):
  row = []
  for down in (0, 20):
    p, pen = run(3.0, down, (0.055, 0.18), (0.02, z))
    row.append(f"{down}deg {p / 3.0:.2f}x")
  p2, _ = run(1.5, 0, (0.055, 0.18), (0.02, z))
  print(
    f"RESULT foot-ball damping ratio {z:.2f}: "
    + ", ".join(row)
    + f", slow 1.5 m/s foot {p2 / 1.5:.2f}x"
  )
