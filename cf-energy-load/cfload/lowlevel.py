"""Drone flight controller: position PD -> thrust vector -> geometric attitude control -> motor mixing.
Vectorised over leading shapes (environments, drones)."""
import numpy as np
from .model import ROTOR_SIGN_XY, ROTOR_REACTION

G = 9.81
E3 = np.array([0.0, 0.0, 1.0])


def quat_to_R(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - w * z); R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y); R[..., 2, 1] = 2 * (y * z + w * x); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def total_inertia(c):
    """Approximate inertia of airframe + marker pack about the combined centre of mass."""
    d = c["drone"]
    m1, m2, h = d["mass_airframe"], d["marker_mass"], d["marker_height"]
    mu = m1 * m2 / (m1 + m2)
    J = np.array(d["inertia_airframe"]) + np.array(d["marker_inertia"])
    J[:2] += mu * h * h
    return J


class Gains:
    def __init__(self, c):
        k = c["control"]; J = total_inertia(c)
        a = 1.0 + k["acc_fb"]
        wn = np.array(k["w_att"]); z = np.array(k["z_att"])
        self.J = J
        self.kR = J * a * wn ** 2
        self.kw = J * a * 2 * z * wn
        self.ka = J * k["acc_fb"]
        self.acc_tau = k["acc_fb_tau"]


class Mixer:
    """Thrust + body torques -> four motor thrusts, giving torque priority over collective thrust."""

    def __init__(self, c):
        a = c["drone"]["rotor_xy"]; kt = c["drone"]["k_torque"]
        x = np.array([s[0] * a for s in ROTOR_SIGN_XY]); y = np.array([s[1] * a for s in ROTOR_SIGN_XY])
        A = np.stack([np.ones(4), y, -x, np.array(ROTOR_REACTION) * kt])
        self.Ainv = np.linalg.inv(A)            # columns: T, tau_x, tau_y, tau_z

    def __call__(self, T, tau, fmax):
        Ai = self.Ainv
        f = (T[..., None] * Ai[:, 0] + tau[..., 0:1] * Ai[:, 1] + tau[..., 1:2] * Ai[:, 2] + tau[..., 2:3] * Ai[:, 3])
        f = f - np.maximum(f.max(-1, keepdims=True) - fmax[..., None], 0.0)
        f = f + np.maximum(-f.min(-1, keepdims=True), 0.0)
        return np.clip(f, 0.0, fmax[..., None])


def attitude_control(R, w, wdot, f_des, g):
    """R (...,3,3), body rates w and filtered angular acceleration wdot (...,3), desired world thrust vector
    f_des (...,3). Returns collective thrust and body torques."""
    b3 = R[..., :, 2]
    T = np.maximum((f_des * b3).sum(-1), 0.0)
    zd = f_des / (np.linalg.norm(f_des, axis=-1, keepdims=True) + 1e-9)
    yd = np.cross(zd, np.array([1.0, 0.0, 0.0]))
    yd /= np.linalg.norm(yd, axis=-1, keepdims=True) + 1e-9
    xd = np.cross(yd, zd)
    Rd = np.stack([xd, yd, zd], -1)
    E = np.einsum("...ji,...jk->...ik", Rd, R) - np.einsum("...ji,...jk->...ik", R, Rd)
    eR = 0.5 * np.stack([E[..., 2, 1], E[..., 0, 2], E[..., 1, 0]], -1)
    tau = -g.kR * eR - g.kw * w - g.ka * wdot + np.cross(w, g.J * w)
    return T, tau


def limit_thrust(fcmd, Tmax, tilt_max):
    """Vertical thrust has priority; the horizontal part is limited by what is left and by the tilt limit.
    Returns the limited command and a saturation flag."""
    fz = np.clip(fcmd[..., 2], 0.05, Tmax)
    hlim = np.minimum(np.sqrt(np.maximum(Tmax ** 2 - fz ** 2, 0.0)), fz * np.tan(tilt_max))
    hn = np.linalg.norm(fcmd[..., :2], axis=-1) + 1e-9
    sat = (fcmd[..., 2] > Tmax) | (hn > hlim)
    out = fcmd.copy()
    out[..., :2] *= np.minimum(1.0, hlim / hn)[..., None]
    out[..., 2] = fz
    return out, sat
