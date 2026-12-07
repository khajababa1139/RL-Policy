"""Wind-wall jet (blowing +y across the strip |x| < half_width) and aerodynamic drag."""
import numpy as np


def jet_shape(x, c):
    w = c["wind"]
    return 0.5 * (np.tanh((x + w["half_width"]) / w["edge"]) - np.tanh((x - w["half_width"]) / w["edge"]))


def wind_at(pos, W, turb, c):
    """Wind velocity at pos (..., 3). W: mean jet speed (...), turb: turbulence state (..., 3)."""
    sh = jet_shape(pos[..., 0], c)
    w = turb * sh[..., None]
    w[..., 1] += W * sh
    return w


def turb_step(turb, sigma, dt, rng, c):
    """Ornstein-Uhlenbeck turbulence, stationary std = sigma."""
    tau = c["wind"]["turb_tau"]
    turb += -turb * (dt / tau) + sigma * np.sqrt(2 * dt / tau) * rng.standard_normal(turb.shape)
    return turb


def drag(v_rel, coef):
    """F = -(c1 + c2 |v|) v"""
    return -(coef[0] + coef[1] * np.linalg.norm(v_rel, axis=-1, keepdims=True)) * v_rel
