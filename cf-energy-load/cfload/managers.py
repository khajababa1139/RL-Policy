"""Load managers: map the 10 Hz observation to (share target for drone 0, path speed target).

Observation layout (see PairEnv.obs): 0-1 loaded voltage - 3.0 V, 2-3 thrust, 4-5 thrust headroom,
6-9 path phase, 10 speed, 11 share, 12 payload error, 13-14 cross-wind correction,
15-16 charge used (nominal model), 17-18 charge before take-off.
"""
import numpy as np
from . import path as pth


def eq(v0=0.8):
    """Equal share, constant speed (battery-blind baseline)."""
    return lambda o, env: (np.full(len(o), 0.5), np.full(len(o), v0))


def soc_rule(K=1.0, v0=0.8):
    """Balance state of charge: resting-voltage estimate before take-off minus a nominal coulomb count."""
    def pol(o, env):
        z = o[:, 17:19] - o[:, 15:17]
        return 0.5 + K * (z[:, 0] - z[:, 1]), np.full(len(o), v0)
    return pol


def volt_rule(K=1.0, v0=0.8):
    """Balance loaded voltage: shift load toward the drone whose pack voltage under load is higher."""
    def pol(o, env):
        return 0.5 + K * (o[:, 0] - o[:, 1]), np.full(len(o), v0)
    return pol


def volt_curv_rule(cfg, K=1.0, v_hi=1.1, a_lat=2.0, lo=0.8, knee=0.4, v_floor=0.05):
    """Voltage balancing + curvature-limited speed profile, derated as the weaker pack's voltage falls."""
    th_g, v_g = pth.speed_profile(cfg, v_hi, a_lat)
    def pol(o, env):
        s = 0.5 + K * (o[:, 0] - o[:, 1])
        th = np.mod(np.arctan2(o[:, 6], o[:, 7]) + 0.04, 2 * np.pi)
        v = np.interp(th, th_g, v_g, period=2 * np.pi)
        vmin = np.minimum(o[:, 0], o[:, 1])
        return s, v * (lo + (1 - lo) * np.clip((vmin - v_floor) / knee, 0, 1))
    return pol


def oracle_const(s_A, v0):
    """Hindsight reference (uses hidden truth): constant share s_A for the drone with the healthier pack
    (lower resistance; tie -> higher initial charge)."""
    def pol(o, env):
        sc = env.sc
        key = -sc["R0"] * 100 + sc["z0"]
        a0 = key[:, 0] >= key[:, 1]
        return np.where(a0, s_A, 1 - s_A), np.full(len(o), v0)
    return pol


DEFAULTS = dict(eq=dict(v0=0.7), soc=dict(K=1.0, v0=0.7), volt=dict(K=1.0, v0=0.7),
                volt_curv=dict(K=1.0, v_hi=1.1, a_lat=2.0, lo=0.8, knee=0.4))


def build(name, cfg, tuned=None):
    """Manager by name, using tuned parameters when available (results/tuned.json)."""
    p = dict(DEFAULTS[name]); p.update((tuned or {}).get(name) or {})
    if name == "eq": return eq(**p)
    if name == "soc": return soc_rule(**p)
    if name == "volt": return volt_rule(**p)
    if name == "volt_curv": return volt_curv_rule(cfg, **p)
    raise KeyError(name)


LABELS = {"eq": "Equal share", "soc": "Balance state of charge", "volt": "Balance loaded voltage",
          "volt_curv": "Voltage + path-speed rule"}
