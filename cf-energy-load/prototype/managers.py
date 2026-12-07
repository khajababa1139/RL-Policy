"""Load managers: map the 5 Hz observation to (share target for drone 0, path speed target)."""
import numpy as np

def eq(v0=1.0):
    return lambda o, sim: (np.full(sim.n, 0.5), np.full(sim.n, v0))

def soc_rule(K=1.0, v0=1.0):
    """Model-based: SoC estimate = resting-voltage SoC before take-off minus coulomb count from the NOMINAL pack model."""
    def pol(o, sim):
        z = o[:, 17:19] - o[:, 15:17]
        return 0.5 + K * (z[:, 0] - z[:, 1]), np.full(sim.n, v0)
    return pol

def volt_rule(K=4.0, v0=1.0):
    """Model-free feedback: push load toward the drone whose loaded pack voltage is higher."""
    def pol(o, sim):
        return 0.5 + K * (o[:, 0] - o[:, 1]), np.full(sim.n, v0)
    return pol

def volt_speed_rule(K=4.0, v_hi=1.1, v_lo=0.8, knee=0.3, jet=1.0):
    """Voltage balancing + speed scheduled on the weaker pack's voltage margin (+ optional slow-down in the jet)."""
    def pol(o, sim):
        s = 0.5 + K * (o[:, 0] - o[:, 1])
        vmin = np.minimum(o[:, 0], o[:, 1])
        v = v_lo + (v_hi - v_lo) * np.clip((vmin - 0.05) / knee, 0, 1)
        windy = np.abs(o[:, 13:15]).max(1) > 0.15          # integrator has built up a cross-wind correction
        near = np.abs(o[:, 6]) < 0.55                      # |x_ref| < ~0.7 m : in / approaching the jet strip
        v = np.where(windy & near, v * jet, v)
        return s, v
    return pol

def volt_margin_rule(K=1.0, v_hi=1.2, v_lo=0.7, m0=0.05, knee=0.15):
    """Voltage balancing + speed scheduled on the smaller thrust headroom (from motor commands)."""
    def pol(o, sim):
        s = 0.5 + K * (o[:, 0] - o[:, 1])
        mg = np.minimum(o[:, 4], o[:, 5])
        return s, v_lo + (v_hi - v_lo) * np.clip((mg - m0) / knee, 0, 1)
    return pol

def oracle_const(s_A, v0):
    """Hindsight reference (uses hidden truth): constant share s_A for the drone with the healthier pack
    (lower resistance; tie -> higher initial SoC)."""
    def pol(o, sim):
        sc = sim.sc
        key = -sc["R0"] * 100 + sc["z0"]
        a0 = key[:, 0] >= key[:, 1]
        return np.where(a0, s_A, 1 - s_A), np.full(sim.n, v0)
    return pol


def speed_profile(v_hi, a_lat, a_lon=0.4, A=1.3, B=0.5, n=720):
    """Classical curvature-limited speed profile for the figure-eight: v <= sqrt(a_lat / curvature),
    then backward/forward passes so braking and acceleration stay within a_lon."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    d1 = np.stack([A * np.cos(th), 2 * B * np.cos(2 * th)], -1); d2 = np.stack([-A * np.sin(th), -4 * B * np.sin(2 * th)], -1)
    sp = np.linalg.norm(d1, axis=1)
    kap = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / sp ** 3
    ds = sp * (2 * np.pi / n)
    v = np.minimum(v_hi, np.sqrt(a_lat / np.maximum(kap, 1e-6)))
    for _ in range(2):
        for i in range(n - 1, -1, -1):
            v[i] = min(v[i], np.sqrt(v[(i + 1) % n] ** 2 + 2 * a_lon * ds[i]))
        for i in range(n):
            v[(i + 1) % n] = min(v[(i + 1) % n], np.sqrt(v[i] ** 2 + 2 * a_lon * ds[i]))
    return th, v


def volt_curv_rule(K=1.0, v_hi=1.3, a_lat=2.0, lo=1.0, knee=0.4):
    """Classical path-aware baseline: voltage balancing + curvature-limited speed profile
    (+ optional derating of the whole profile as the weaker pack's voltage falls)."""
    th_g, v_g = speed_profile(v_hi, a_lat)
    def pol(o, sim):
        s = 0.5 + K * (o[:, 0] - o[:, 1])
        th = np.mod(np.arctan2(o[:, 6], o[:, 7]) + 0.04, 2 * np.pi)
        v = np.interp(th, th_g, v_g, period=2 * np.pi)
        vmin = np.minimum(o[:, 0], o[:, 1])
        return s, v * (lo + (1 - lo) * np.clip((vmin - 0.05) / knee, 0, 1))
    return pol
