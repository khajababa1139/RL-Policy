"""1S LiPo flight pack: open-circuit voltage, sag under load, charge, voltage-limited thrust.
All functions are vectorised over any leading shape."""
import numpy as np


def ocv(soc, c):
    b = c["battery"]
    return np.interp(soc, b["ocv_soc"], b["ocv_v"])


def resistance(soc, r0, c):
    b = c["battery"]
    return r0 * (1.0 + b["r_low_gain"] * np.exp(-np.maximum(soc, 0.0) / b["r_low_scale"]))


def power(f_motor, c):
    """Electrical power [W] from the four motor thrusts [N] (last axis = motors)."""
    return c["power"]["p0"] + c["power"]["k_motor"] * (np.maximum(f_motor, 0.0) ** 1.5).sum(-1)


def load(soc, P, r0, c):
    """Current [A] and loaded terminal voltage [V] when the pack delivers power P."""
    e = ocv(soc, c); R = resistance(soc, r0, c)
    disc = e * e - 4.0 * R * P
    I = (e - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * R)
    return I, e - I * R


def f_motor_max(V, c):
    """Per-motor thrust cap [N] at loaded voltage V."""
    d = c["drone"]
    return d["f_motor_max"] * np.clip((V / d["v_ref"]) ** 2, 0.0, 1.0)
