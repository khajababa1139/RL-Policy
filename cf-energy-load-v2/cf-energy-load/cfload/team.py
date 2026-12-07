"""Team interface: everything between measurements and drone set-points, except the neural network.

The SAME code runs in simulation (cfload/delivery.py) and on the ground PC (deploy/ground_station.py):

    measurements -> battery belief filter -> thrust-envelope forecast -> observation -> [policy] -> action
    action -> configuration decoder (payload velocity, formation heading, one cable angle per drone) -> set-points

All arrays are batched over n environments (n = 1 on hardware). Drone index is the second axis.

Action (7 numbers, the network's raw output; tanh is applied here):
    0-2  commanded payload velocity (x, y, z)
    3    formation heading rate
    4    stop flag (> 0 held for `stop_hold` policy steps with the payload on the floor ends the mission)
    5-6  cable angle from vertical for drone 0 and drone 1.  The drone that flies more directly above the
         payload (smaller angle) carries more:  share_0 = tan(b1) / (tan(b0) + tan(b1)).
"""
import numpy as np
from . import battery

N_ACT = 7
N_GLOB = 27
N_TOK = 41
N_OBS = N_GLOB + 2 * N_TOK
# token slices
TOK_BATT = 14            # everything from here on is battery information
TOK_BELIEF = 16
TOK_FORECAST = 20
TOK_HIST = 25
BATTERY_OBS = ("none", "voltage", "history", "belief", "forecast")
G = 9.81


def ocv_slope(z, c, eps=0.01):
    return (battery.ocv(z + eps, c) - battery.ocv(z - eps, c)) / (2 * eps)


def loaded_voltage(z, P, r0, c):
    """Terminal voltage when a pack at charge z with resistance parameter r0 delivers power P."""
    e = battery.ocv(z, c); R = battery.resistance(z, r0, c)
    disc = e * e - 4.0 * R * P
    return np.where(disc > 0, 0.5 * (e + np.sqrt(np.maximum(disc, 0.0))), 0.5 * e)


def power_from_thrust(T, c):
    """Electrical power from total thrust, assuming the four motors share it equally."""
    return c["power"]["p0"] + 0.5 * c["power"]["k_motor"] * np.maximum(T, 0.0) ** 1.5


def static_share(beta):
    """Vertical load share of drone 0 for cable angles beta (n, 2)."""
    t = np.tan(beta)
    return t[:, 1] / (t[:, 0] + t[:, 1])


class BatteryBelief:
    """Extended Kalman filter on [state of charge, pack resistance] per drone, from voltage and power only.
    V = OCV(z) - I R(z; r),   I = P / V,   dz/dt = -I / (3600 Q_nom)."""

    def __init__(self, n, c, nd=2):
        self.c = c; b = c["belief"]
        self.z = np.full((n, nd), b["z0"]); self.r = np.full((n, nd), b["r0"])
        self.P = np.zeros((n, nd, 3))            # P00, P01, P11
        self.reset(np.arange(n))

    def reset(self, idx):
        b = self.c["belief"]
        self.z[idx] = b["z0"]; self.r[idx] = b["r0"]
        self.P[idx, :, 0] = b["sz0"] ** 2; self.P[idx, :, 1] = 0.0; self.P[idx, :, 2] = b["sr0"] ** 2

    def update(self, V, Pw, dt):
        c = self.c; b = c["belief"]; bt = c["battery"]
        I = Pw / np.maximum(V, 2.5)
        z = self.z - I * dt / (3600.0 * b["q_nom_ah"])
        P00 = self.P[..., 0] + b["q_z"] ** 2 * dt; P01 = self.P[..., 1]; P11 = self.P[..., 2] + b["q_r"] ** 2 * dt
        zc = np.clip(z, 0.0, 1.0)
        ex = np.exp(-zc / bt["r_low_scale"])
        k = 1.0 + bt["r_low_gain"] * ex; dk = -(bt["r_low_gain"] / bt["r_low_scale"]) * ex
        h = battery.ocv(zc, c) - I * self.r * k
        H0 = ocv_slope(zc, c) - I * self.r * dk; H1 = -I * k
        S = H0 * H0 * P00 + 2 * H0 * H1 * P01 + H1 * H1 * P11 + b["r_v"] ** 2
        K0 = (P00 * H0 + P01 * H1) / S; K1 = (P01 * H0 + P11 * H1) / S
        y = V - h
        self.z = np.clip(z + K0 * y, 0.0, 1.05)
        self.r = np.clip(self.r + K1 * y, 0.03, 0.40)
        n00 = P00 - K0 * (H0 * P00 + H1 * P01)
        n01 = P01 - K0 * (H0 * P01 + H1 * P11)
        n11 = P11 - K1 * (H0 * P01 + H1 * P11)
        self.P[..., 0] = np.maximum(n00, 1e-8); self.P[..., 1] = n01; self.P[..., 2] = np.maximum(n11, 1e-8)

    @property
    def sigma(self):
        return np.sqrt(self.P[..., 0]), np.sqrt(self.P[..., 2])


def forecast(z, r, T, c):
    """Thrust-envelope forecast per drone from the belief (z, r) for a drone that has to keep producing thrust T.
    Returns (..., 5): thrust margin after 10 / 30 / 60 s, time until the pack can no longer hold T, and the margin
    if the drone had to add `peak_dT` newtons right now.  Margins are fractions of the full-voltage thrust ceiling."""
    b = c["belief"]; Tmax0 = 4 * c["drone"]["f_motor_max"]; q = 3600.0 * b["q_nom_ah"]
    Pw = power_from_thrust(T, c)
    zc = np.clip(z, 0.0, 1.0)
    I = Pw / np.maximum(loaded_voltage(zc, Pw, r, c), 2.5)
    out = np.empty(np.shape(z) + (5,))
    for j, H in enumerate(b["horizons"]):
        zH = np.clip(zc - I * H / q, 0.0, 1.0)
        out[..., j] = (4 * battery.f_motor_max(loaded_voltage(zH, Pw, r, c), c) - T) / Tmax0
    Hs = np.linspace(0.0, b["t_grid_max"], 19)
    zg = np.clip(zc[..., None] - I[..., None] * Hs / q, 0.0, 1.0)
    Vg = loaded_voltage(zg, Pw[..., None], r[..., None], c)
    bad = (Vg < c["battery"]["v_cut"]) | (4 * battery.f_motor_max(Vg, c) < T[..., None] + c["supervisor"]["hr_min"]) | (zg <= c["battery"]["soc_min"])
    first = np.where(bad.any(-1), bad.argmax(-1), len(Hs) - 1)
    out[..., 3] = Hs[first] / 120.0
    Tp = T + b["peak_dT"]
    out[..., 4] = (4 * battery.f_motor_max(loaded_voltage(zc, power_from_thrust(Tp, c), r, c), c) - Tp) / Tmax0
    return out


class Team:
    def __init__(self, n, cfg, battery_obs="forecast"):
        assert battery_obs in BATTERY_OBS, battery_obs
        self.c = c = cfg; self.n = n; self.battery_obs = battery_obs
        t = c["team"]
        self.l = c["cable"]["length"]
        self.hook = np.array([0.0, 0.0, -c["drone"]["hook_z"]])
        self.bmin = np.deg2rad(t["beta_min_deg"]); self.bmax = np.deg2rad(t["beta_max_deg"])
        self.Tmax0 = 4 * c["drone"]["f_motor_max"]
        z = np.zeros
        self.r = z((n, 3)); self.vr = z((n, 3)); self.a_ref = z((n, 3)); self.psi = z(n)
        self.beta = np.full((n, 2), np.deg2rad(t["beta_init_deg"]))
        self.u = z((n, 2, 3)); self.u[:, :, 2] = 1.0
        self.v_cmd = z((n, 3)); self.psid = z(n); self.beta_tgt = self.beta.copy(); self.stop = np.zeros(n, bool)
        self.stop_count = np.zeros(n, int); self.prev = z((n, N_ACT))
        self.p_sp = z((n, 2, 3)); self.v_sp = z((n, 2, 3)); self.a_sp = z((n, 2, 3)); self.o = z((n, 3)); self.od = z((n, 3))
        self.rad = c["payload"]["radius"]
        self.belief = BatteryBelief(n, c)
        self.Pf = np.full((n, 2), 11.0); self.Tf = np.full((n, 2), 0.46); self.Vf = np.full((n, 2), 3.8)
        self.Tc = np.zeros((n, 2))               # thrust while carrying, remembered across set-downs
        H = c["belief"]["hist_len"]
        self.hist = z((n, 2, 2, H)); self.hist_t = z(n)
        self.fc = z((n, 2, 5))

    # ------------------------------------------------------------------ reset
    def reset(self, idx, p, pL, vbat):
        """Start from the measured drone positions p (k, 2, 3), payload position pL (k, 3) and voltages (k, 2)."""
        t = self.c["team"]; k = len(idx)
        d = p[:, 0] - p[:, 1]
        self.psi[idx] = np.arctan2(d[:, 1], d[:, 0])
        self.beta[idx] = np.deg2rad(t["beta_init_deg"]); self.beta_tgt[idx] = self.beta[idx]
        self.r[idx] = pL; self.r[idx, 2] = pL[:, 2] - 0.02          # start with slack cables
        self.vr[idx] = 0; self.a_ref[idx] = 0; self.v_cmd[idx] = 0; self.psid[idx] = 0
        self.stop[idx] = False; self.stop_count[idx] = 0; self.prev[idx] = 0
        self.belief.reset(idx)
        self.Vf[idx] = vbat; self.Tf[idx] = 0.46; self.Pf[idx] = power_from_thrust(self.Tf[idx], self.c); self.Tc[idx] = 0.0
        self.hist[idx, :, 0, :] = (vbat - 3.5)[:, :, None]; self.hist[idx, :, 1, :] = (self.Pf[idx] / 20.0)[:, :, None]
        self.hist_t[idx] = 0
        self.u[idx] = self._dirs(idx)
        self.p_sp[idx] = self.r[idx][:, None, :] + self.l * self.u[idx] + self.hook
        self.v_sp[idx] = 0; self.a_sp[idx] = 0; self.o[idx] = 0; self.od[idx] = 0
        self.fc[idx] = self._forecast(idx)

    # ------------------------------------------------------------------ action
    def act(self, a_raw, grounded):
        """Store one policy action (n, 7), raw network output. Call at the policy rate."""
        t = self.c["team"]
        a = np.tanh(a_raw)
        v = a[:, :3] * np.array([t["v_h_max"], t["v_h_max"], t["v_z_max"]])
        nh = np.linalg.norm(v[:, :2], axis=1) + 1e-9
        v[:, :2] *= np.minimum(1.0, t["v_h_max"] / nh)[:, None]
        self.v_cmd = v
        self.psid = a[:, 3] * t["psi_rate"]
        self.beta_tgt = self.bmin + 0.5 * (a[:, 5:7] + 1.0) * (self.bmax - self.bmin)
        self.stop = a[:, 4] > 0.0
        self.stop_count = np.where(self.stop & grounded, self.stop_count + 1, 0)
        self.prev = a

    def encode(self, v_cmd, psid, beta_tgt, stop):
        """Inverse of act(): the raw action that requests these physical commands (for scripted managers)."""
        t = self.c["team"]
        a = np.empty((len(psid), N_ACT))
        a[:, :3] = v_cmd / np.array([t["v_h_max"], t["v_h_max"], t["v_z_max"]])
        a[:, 3] = psid / t["psi_rate"]
        a[:, 4] = np.where(stop, 0.4, -0.4)                   # kept close to the threshold so that learning can move it
        a[:, 5:7] = 2.0 * (beta_tgt - self.bmin) / (self.bmax - self.bmin) - 1.0
        return np.arctanh(np.clip(a, -0.999, 0.999))

    @property
    def stop_now(self):
        return self.stop_count >= self.c["team"]["stop_hold"]

    # ------------------------------------------------------------------ decoder
    def _dirs(self, idx=slice(None)):
        """Unit vectors from the payload to each drone for the present heading, cable angles and acceleration."""
        a = self.a_ref[idx]
        ez = np.stack([a[:, 0], a[:, 1], G + np.maximum(a[:, 2], -5.0)], -1)
        ez /= np.linalg.norm(ez, axis=1, keepdims=True)
        ax = np.stack([np.cos(self.psi[idx]), np.sin(self.psi[idx]), np.zeros_like(self.psi[idx])], -1)
        ex = ax - (ax * ez).sum(1, keepdims=True) * ez
        ex /= np.linalg.norm(ex, axis=1, keepdims=True)
        b = self.beta[idx]
        u0 = np.sin(b[:, 0:1]) * ex + np.cos(b[:, 0:1]) * ez
        u1 = -np.sin(b[:, 1:2]) * ex + np.cos(b[:, 1:2]) * ez
        return np.stack([u0, u1], 1)

    def advance(self, dt, pL, vL, grounded):
        """Integrate the commanded configuration by dt and return drone set-points (position, velocity, acceleration).
        pL, vL: measured payload position / velocity; grounded: payload resting on the floor."""
        t = self.c["team"]; ar = self.c["arena"]
        # the commanded payload point follows the velocity command with limited acceleration and limited jerk
        a_cmd = t["k_v"] * (self.v_cmd - self.vr)
        nh = np.linalg.norm(a_cmd[:, :2], axis=1) + 1e-9
        a_cmd[:, :2] *= np.minimum(1.0, t["a_h_max"] / nh)[:, None]
        a_cmd[:, 2] = np.clip(a_cmd[:, 2], -t["a_v_max"], t["a_v_max"])
        self.a_ref += (a_cmd - self.a_ref) * (dt / (t["a_tau"] + dt))
        self.vr = self.vr + self.a_ref * dt
        r = self.r + self.vr * dt
        # the commanded payload point stays on a leash around the measured payload and inside the pit
        e = r[:, :2] - pL[:, :2]
        ne = np.linalg.norm(e, axis=1) + 1e-9
        r[:, :2] = pL[:, :2] + e * np.minimum(1.0, t["leash_xy"] / ne)[:, None]
        r[:, 2] = np.clip(r[:, 2], self.rad - t["leash_down"], pL[:, 2] + t["leash_up"])
        bx, by, bz = t["anchor_box"]
        r[:, 0] = np.clip(r[:, 0], -bx, bx); r[:, 1] = np.clip(r[:, 1], -by, by); r[:, 2] = np.minimum(r[:, 2], bz)
        self.vr = np.where(np.abs(r - (self.r + self.vr * dt)) > 1e-9, (r - self.r) / dt, self.vr)   # leash / walls stop the point
        self.r = r
        self.psi = self.psi + self.psid * dt
        self.beta = self.beta + np.clip(self.beta_tgt - self.beta, -t["beta_rate"] * dt, t["beta_rate"] * dt)
        u = self._dirs()
        p_sp = self.r[:, None, :] + self.l * u + self.hook
        v_sp = self.vr[:, None, :] + np.clip(self.l * (u - self.u) / dt, -1.0, 1.0)
        # swing damping: accelerate the suspension the way the payload moves relative to it.  Position, velocity and
        # acceleration of the correction are sent together, so the drones follow it without the lag of a position loop.
        rel = (vL - (v_sp.mean(1) + self.od))[:, :2]          # payload relative to the commanded drone motion
        odd = t["k_sw"] * rel - 2.0 * t["sw_leak"] * self.od[:, :2] - t["sw_leak"] ** 2 * self.o[:, :2]
        odd = np.where(grounded[:, None], -4.0 * self.od[:, :2] - 4.0 * self.o[:, :2], np.clip(odd, -t["sw_max"], t["sw_max"]))
        self.od[:, :2] += odd * dt
        self.o[:, :2] = np.clip(self.o[:, :2] + self.od[:, :2] * dt, -0.25, 0.25)
        a = self.a_ref.copy(); a[:, :2] += odd
        p_sp += self.o[:, None, :]
        p_sp[:, :, 0] = np.clip(p_sp[:, :, 0], -ar["x"] + 0.12, ar["x"] - 0.12)
        p_sp[:, :, 1] = np.clip(p_sp[:, :, 1], -ar["y"] + 0.12, ar["y"] - 0.12)
        p_sp[:, :, 2] = np.clip(p_sp[:, :, 2], t["drone_z_min"], ar["z"] - 0.12)
        self.v_sp = v_sp + self.od[:, None, :]
        self.a_sp = np.repeat(a[:, None, :], 2, 1)
        self.u = u; self.p_sp = p_sp
        return self.p_sp, self.v_sp, self.a_sp

    # ------------------------------------------------------------------ battery belief + history
    def _forecast(self, idx=slice(None)):
        """Forecast at the larger of the present thrust and the thrust last needed to carry the load."""
        T = np.maximum(self.Tf[idx], self.Tc[idx])
        return forecast(self.belief.z[idx], self.belief.r[idx], T, self.c)

    def filter(self, vbat, thrust, dt, grounded):
        """Feed one voltage / thrust measurement per drone (n, 2). Call at the policy rate."""
        c = self.c; b = c["belief"]
        Pw = power_from_thrust(thrust, c)
        self.belief.update(vbat, Pw, dt)
        a = dt / (1.0 + dt)
        self.Vf += (vbat - self.Vf) * a; self.Tf += (thrust - self.Tf) * a; self.Pf += (Pw - self.Pf) * a
        air = ~grounded[:, None]
        self.Tc = np.where(air, np.where(self.Tc > 0, self.Tc + (thrust - self.Tc) * (dt / (2.0 + dt)), self.Tf), self.Tc)
        self.fc = self._forecast()
        self.hist_t += dt
        roll = self.hist_t >= b["hist_dt"]
        if roll.any():
            i = np.nonzero(roll)[0]
            self.hist[i, :, :, 1:] = self.hist[i, :, :, :-1]
            self.hist[i, :, 0, 0] = self.Vf[i] - 3.5; self.hist[i, :, 1, 0] = self.Pf[i] / 20.0
            self.hist_t[i] = 0.0

    # ------------------------------------------------------------------ observation
    def observe(self, m):
        """m: dict of measurements  p, v (n,2,3); tilt (n,2,2); thrust (n,2); pL, vL (n,3); grounded, armed (n,);
        goal (n,2).  Returns the observation (n, N_OBS) = [global | drone 0 token | drone 1 token]."""
        c = self.c; n = self.n; ar = c["arena"]; t = c["team"]
        o = np.zeros((n, N_OBS))
        pL, vL = m["pL"], m["vL"]
        o[:, 0] = pL[:, 0] / ar["x"]; o[:, 1] = pL[:, 1] / ar["y"]; o[:, 2] = pL[:, 2]
        o[:, 3:6] = vL / 1.5
        o[:, 6] = m["grounded"]
        g = m["goal"] - pL[:, :2]
        o[:, 7:9] = g / 2.0; o[:, 9] = np.linalg.norm(g, axis=1) / 3.0
        o[:, 10:13] = (self.r - pL) / 0.3
        o[:, 13:16] = self.vr / 1.5
        o[:, 16] = m["armed"]
        o[:, 17] = np.minimum(self.stop_count / t["stop_hold"], 1.0)
        o[:, 18:23] = self.prev[:, :5]
        o[:, 23:25] = np.clip(g / 0.25, -1.0, 1.0)                               # fine scale near the goal: payload,
        o[:, 25:27] = np.clip((m["goal"] - self.r[:, :2]) / 0.25, -1.0, 1.0)     # and the commanded payload point
        sz, sr = self.belief.sigma
        Tmax_now = 4 * battery.f_motor_max(self.Vf, c)
        for k in range(2):
            T = o[:, N_GLOB + k * N_TOK: N_GLOB + (k + 1) * N_TOK]
            T[:, 0:3] = (m["p"][:, k] - pL) / 0.5
            T[:, 3:6] = m["v"][:, k] / 1.5
            T[:, 6:8] = m["tilt"][:, k] / 0.5
            T[:, 8] = m["thrust"][:, k] / self.Tmax0
            T[:, 9:12] = (self.p_sp[:, k] - m["p"][:, k]) / 0.2
            T[:, 12] = 2.0 * (self.beta[:, k] - self.bmin) / (self.bmax - self.bmin) - 1.0
            T[:, 13] = self.prev[:, 5 + k]
            T[:, 14] = self.Vf[:, k] - 3.5
            T[:, 15] = (Tmax_now[:, k] - self.Tf[:, k]) / self.Tmax0
            T[:, 16] = self.belief.z[:, k]
            T[:, 17] = (self.belief.r[:, k] - 0.13) / 0.05
            T[:, 18] = sz[:, k] * 5.0
            T[:, 19] = sr[:, k] / 0.03
            T[:, 20:25] = self.fc[:, k]
            T[:, 25:33] = self.hist[:, k, 0]; T[:, 33:41] = self.hist[:, k, 1]
            mode = self.battery_obs
            if mode == "none": T[:, TOK_BATT:] = 0.0
            elif mode == "voltage": T[:, TOK_BELIEF:] = 0.0
            elif mode == "history": T[:, TOK_BELIEF:TOK_HIST] = 0.0
            elif mode == "belief": T[:, TOK_FORECAST:] = 0.0
            else: T[:, TOK_HIST:] = 0.0
        return o
