"""Generate the MuJoCo models (MJCF) from the config."""
import os
import numpy as np
from .params import ROOT

# Rotor layout (x forward, y left, z up). M1 front-right, M2 back-right, M3 back-left, M4 front-left.
# M1 and M3 carry counter-clockwise propellers, whose reaction torque on the body is about -z.
# Check against the Bitcraze firmware documentation before using this on hardware.
ROTOR_SIGN_XY = [(+1, -1), (-1, -1), (-1, +1), (+1, +1)]
ROTOR_REACTION = [-1, +1, -1, +1]


def _drone(name, pos, c, rgba):
    d = c["drone"]; a = d["rotor_xy"]
    I = d["inertia_airframe"]; Im = d["marker_inertia"]
    s = f'''
    <body name="{name}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}">
      <freejoint name="{name}_free"/>
      <inertial pos="0 0 0" mass="{d['mass_airframe']}" diaginertia="{I[0]} {I[1]} {I[2]}"/>
      <geom type="box" size="0.02 0.012 0.006" rgba="{rgba}" contype="0" conaffinity="0"/>
      <site name="{name}_hook" pos="0 0 {d['hook_z']}" size="0.003"/>'''
    for k, (sx, sy) in enumerate(ROTOR_SIGN_XY):
        s += f'''
      <site name="{name}_m{k+1}" pos="{sx*a} {sy*a} 0" size="0.002"/>
      <geom type="cylinder" pos="{sx*a} {sy*a} 0.004" size="0.0275 0.001" rgba="0.6 0.6 0.6 0.4" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0 0 0 {sx*a} {sy*a} 0" size="0.002" rgba="0.15 0.15 0.15 1" contype="0" conaffinity="0"/>'''
    s += f'''
      <body name="{name}_marker" pos="0 0 {d['marker_height']}">
        <inertial pos="0 0 0" mass="{d['marker_mass']}" diaginertia="{Im[0]} {Im[1]} {Im[2]}"/>
        <geom type="box" size="0.015 0.010 0.004" rgba="0.2 0.4 0.9 1" contype="0" conaffinity="0"/>
        <geom type="sphere" pos="0 0 0.008" size="0.004" rgba="0.3 0.6 1 1" contype="0" conaffinity="0"/>
      </body>
    </body>'''
    return s


def _actuators(name, c):
    d = c["drone"]; s = ""
    for k, r in enumerate(ROTOR_REACTION):
        s += f'''
    <motor name="{name}_m{k+1}" site="{name}_m{k+1}" gear="0 0 1 0 0 {r*d['k_torque']}" ctrlrange="0 {d['f_motor_max']}" ctrllimited="true"/>'''
    return s


def _header(c, name, floor_contact=False):
    ar = c["arena"]; w = c["wind"]
    if floor_contact:
        return _header(c, name).replace('<flag contact="disable"/>', '').replace(
            'material="grid" contype="0" conaffinity="0"', 'material="grid" contype="1" conaffinity="1"')
    hw = float(np.mean(w["half_width"]))
    return f'''<mujoco model="{name}">
  <compiler angle="radian"/>
  <option timestep="{c['sim']['dt']}" integrator="Euler" gravity="0 0 -9.81">
    <flag contact="disable"/>
  </option>
  <visual><global offwidth="1280" offheight="720"/><map znear="0.01"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".85 .85 .85" rgb2=".75 .75 .75" width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="8 6"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" diffuse=".9 .9 .9"/>
    <geom name="floor" type="plane" size="{ar['x']} {ar['y']} 0.01" material="grid" contype="0" conaffinity="0"/>
    <geom name="jet" type="box" pos="0 0 {ar['z']/2}" size="{hw} {ar['y']} {ar['z']/2}" rgba="0.3 0.6 1 0.06" contype="0" conaffinity="0"/>'''


def single_xml(c):
    s = _header(c, "cf21bl_single")
    s += _drone("cf0", (0, 0, 1.0), c, "0.1 0.1 0.1 1")
    s += "\n  </worldbody>\n  <actuator>" + _actuators("cf0", c) + "\n  </actuator>\n</mujoco>\n"
    return s


def pair_xml(c):
    p = c["path"]; cab = c["cable"]; pl = c["payload"]
    l = cab["length"]; d = p["d_sep"]
    h = float(np.sqrt(l * l - (d / 2) ** 2))
    z0 = p["z"]
    m = pl["mass"]; r = pl["radius"]; I = 0.4 * m * r * r
    s = _header(c, "cf21bl_pair_payload")
    s += _drone("cf0", (+d / 2, 0, z0 + h - c["drone"]["hook_z"]), c, "0.1 0.1 0.1 1")
    s += _drone("cf1", (-d / 2, 0, z0 + h - c["drone"]["hook_z"]), c, "0.5 0.1 0.1 1")
    s += f'''
    <body name="payload" pos="0 0 {z0}">
      <freejoint name="payload_free"/>
      <inertial pos="0 0 0" mass="{m}" diaginertia="{I} {I} {I}"/>
      <geom type="sphere" size="{r}" rgba="0.95 0.6 0.1 1" contype="0" conaffinity="0"/>
      <site name="payload_hook" pos="0 0 0" size="0.003"/>
    </body>
  </worldbody>
  <tendon>'''
    for k in range(2):
        s += f'''
    <spatial name="cable{k}" limited="true" range="0 {l}" width="0.0015" rgba="0.1 0.1 0.1 1"
             solreflimit="{cab['solref'][0]} {cab['solref'][1]}" solimplimit="{cab['solimp'][0]} {cab['solimp'][1]} {cab['solimp'][2]}">
      <site site="cf{k}_hook"/><site site="payload_hook"/>
    </spatial>'''
    s += "\n  </tendon>\n  <actuator>" + _actuators("cf0", c) + _actuators("cf1", c) + "\n  </actuator>"
    s += '''
  <sensor>
    <tendonlimitfrc name="tension0" tendon="cable0"/>
    <tendonlimitfrc name="tension1" tendon="cable1"/>
  </sensor>
</mujoco>
'''
    return s


def delivery_xml(c):
    """Two drones + payload for the delivery task: the payload (and only the payload) collides with the floor."""
    cab = c["cable"]; pl = c["payload"]; l = cab["length"]
    m = pl["mass"]; r = pl["radius"]; I = 0.4 * m * r * r
    s = _header(c, "cf21bl_delivery", floor_contact=True)
    s += _drone("cf0", (+0.25, 0, 0.47), c, "0.1 0.1 0.1 1")
    s += _drone("cf1", (-0.25, 0, 0.47), c, "0.5 0.1 0.1 1")
    s += f'''
    <body name="payload" pos="0 0 {r}">
      <freejoint name="payload_free"/>
      <inertial pos="0 0 0" mass="{m}" diaginertia="{I} {I} {I}"/>
      <geom name="payload" type="sphere" size="{r}" rgba="0.95 0.6 0.1 1" contype="1" conaffinity="1" condim="6" friction="0.9 0.02 0.02"/>
      <site name="payload_hook" pos="0 0 0" size="0.003"/>
    </body>
    <body name="goal" mocap="true" pos="0 0 0.002">
      <geom type="cylinder" size="0.10 0.001" rgba="0.1 0.7 0.2 0.5" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <tendon>'''
    for k in range(2):
        s += f'''
    <spatial name="cable{k}" limited="true" range="0 {l}" width="0.0015" rgba="0.1 0.1 0.1 1"
             solreflimit="{cab['solref'][0]} {cab['solref'][1]}" solimplimit="{cab['solimp'][0]} {cab['solimp'][1]} {cab['solimp'][2]}">
      <site site="cf{k}_hook"/><site site="payload_hook"/>
    </spatial>'''
    s += "\n  </tendon>\n  <actuator>" + _actuators("cf0", c) + _actuators("cf1", c) + "\n  </actuator>"
    s += '''
  <sensor>
    <tendonlimitfrc name="tension0" tendon="cable0"/>
    <tendonlimitfrc name="tension1" tendon="cable1"/>
  </sensor>
</mujoco>
'''
    return s


def write_models(c):
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    for name, xml in (("cf21bl.xml", single_xml(c)), ("pair_payload.xml", pair_xml(c))):
        with open(os.path.join(ROOT, "models", name), "w") as f:
            f.write(xml)
