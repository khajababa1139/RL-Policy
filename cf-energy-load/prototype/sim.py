"""
Two Crazyflie 2.1 Brushless drones carrying a cable-suspended point load.
Vectorised (N parallel environments) numpy simulation for load-manager studies.

Layers
  physics   : point-mass drones with lagged, voltage-limited thrust vectors,
              unilateral spring-damper cables, payload, drag, wind-wall jet
  battery   : 1S LiPo, OCV(SoC), SoC-dependent internal resistance, power-based current
  low level : formation controller with cable-force feedforward (same for every manager)
  manager   : chooses load share s and path speed v at 5 Hz  <- what is being compared

Parameter sources
  mass 37 g with guards (Bitcraze datasheet) + ~3 g deck/LED            -> 40 g
  max thrust 30 g per motor (datasheet); 3:1 T/W (Graefe et al. 2026)   -> 1.177 N
  motor time constant 50 ms (Graefe et al. 2026) + attitude loop         -> 80 ms thrust-vector lag
  ~5 g/W hover efficiency, >10 min hover at 32 g (Bitcraze blog)         -> P = P0 + kP*T^1.5
  350 mAh 1S pack (datasheet); pack resistance is an ASSUMPTION (0.11 ohm new)
"""
import numpy as np

G = 9.81
OCV_Z = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0])
OCV_V = np.array([3.30, 3.60, 3.68, 3.73, 3.77, 3.80, 3.84, 3.87, 3.92, 3.98, 4.08, 4.20])

DEFAULTS = dict(
    # --- drone
    mq=0.040, Tmax0=1.177, V_ref=3.9, tau_f=0.08, tilt_max=np.deg2rad(35.0),
    c1q=0.008, c2q=0.003,           # drag  F = -(c1 + c2|v|) v   [N s/m, N s2/m2]
    # --- power / battery
    P0=0.5, kP=33.6,                # W, W/N^1.5
    V_cut=3.0, tau_V=1.0, hr_min=0.02, tau_hr=0.5,
    # --- cable / payload
    l=0.50, kc=30.0, cc=1.0, c1L=0.002, c2L=0.004,
    # --- path (figure-eight inside 4 x 3 x 2 m mocap volume, centred at origin)
    A=1.3, B=0.5, zL=0.85, d_sep=0.50,
    # --- wind wall: jet blowing +y across the strip |x| < jet_hw
    jet_hw=0.5, jet_edge=0.12, turb_tau=0.25,
    # --- controller
    w_pos=7.0, zeta=0.9, ki=1.0, int_max=0.20, k_sw=0.2, ki_L=0.5, iL_max=0.15, tau_u=0.05,
    # --- manager interface
    dt=0.01, n_sub=20, s_min=0.2, s_max=0.8, v_min=0.3, v_max=1.6,
    s_rate=0.4, a_max=0.5, t_max=600.0,
    # --- limits of the mocap volume
    X=2.0, Y=1.5, Z=2.0,
)


def lam_table(l, d):
    """Internal (horizontal) cable force per unit payload weight that gives horizontal
    drone separation d for a vertical load share s."""
    s = np.linspace(0.05, 0.95, 181)
    lo = np.zeros_like(s); hi = np.full_like(s, 20.0)
    for _ in range(60):
        m = 0.5 * (lo + hi)
        g = l * (m / np.sqrt(m * m + s * s) + m / np.sqrt(m * m + (1 - s) ** 2)) - d
        hi = np.where(g > 0, m, hi); lo = np.where(g > 0, lo, m)
    return s, 0.5 * (lo + hi)


def sample_scenarios(n, rng, kind="random", wind=None):
    """Per-environment physical parameters. Index 0 = drone on +x side, 1 = drone on -x side."""
    sc = dict(
        Q=np.full((n, 2), 0.350), R0=np.full((n, 2), 0.11), z0=np.full((n, 2), 1.0),
        mL=np.full(n, 0.040), W=np.zeros(n), TI=np.full(n, 0.15),
        th0=rng.uniform(0, 2 * np.pi, n),
    )
    if kind == "random":            # training distribution (domain randomisation)
        sc["Q"] = rng.uniform(0.28, 0.36, (n, 2))
        sc["R0"] = rng.uniform(0.09, 0.17, (n, 2))
        sc["z0"] = rng.uniform(0.40, 1.0, (n, 2))
        sc["mL"] = rng.uniform(0.030, 0.050, n)
        sc["W"] = np.where(rng.random(n) < 0.35, 0.0, rng.uniform(1.0, 4.5, n))
        sc["TI"] = rng.uniform(0.08, 0.22, n)
    elif kind == "matched":
        pass
    elif kind == "soc":             # one pack starts at 70 %
        sc["z0"][:, 1] = 0.70
    elif kind == "aged":            # one aged pack: more resistance, less capacity
        sc["R0"][:, 1] = 0.15; sc["Q"][:, 1] = 0.310
    elif kind == "aged_soc":        # aged pack is full, healthy pack is at 75 %
        sc["R0"][:, 1] = 0.15; sc["Q"][:, 1] = 0.310; sc["z0"][:, 0] = 0.75
    else:
        raise ValueError(kind)
    if kind != "random":
        # random which side the weaker drone flies on
        flip = rng.random(n) < 0.5
        for k in ("Q", "R0", "z0"):
            sc[k][flip] = sc[k][flip][:, ::-1]
    if wind is not None:
        sc["W"] = np.full(n, float(wind))
    return sc


class Sim:
    n_obs = 19
    n_act = 2

    def __init__(self, n, seed=0, sampler=None, **over):
        self.c = dict(DEFAULTS); self.c.update(over)
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.sampler = sampler or (lambda k, rng: sample_scenarios(k, rng, "random"))
        self.s_grid, self.lam_grid = lam_table(self.c["l"], self.c["d_sep"])
        self.ex = np.array([1.0, 0.0, 0.0]); self.e3 = np.array([0.0, 0.0, 1.0])
        self.sc = self.sampler(n, self.rng)
        self._alloc()
        self.reset_idx(np.arange(n), resample=False)

    # ------------------------------------------------------------------ state
    def _alloc(self):
        n = self.n; z = np.zeros
        self.p = z((n, 2, 3)); self.v = z((n, 2, 3)); self.f = z((n, 2, 3))
        self.pL = z((n, 3)); self.vL = z((n, 3))
        self.soc = z((n, 2)); self.Vt = z((n, 2)); self.Vf = z((n, 2)); self.used = z((n, 2))
        self.th = z(n); self.vref = z(n); self.thd_prev = z(n)
        self.s = z(n); self.s_tgt = z(n); self.v_tgt = z(n)
        self.integ = z((n, 2, 3)); self.uf = z((n, 2, 3)); self.turb = z((n, 3, 3)); self.iL = z((n, 3))
        self.t = z(n); self.dist = z(n); self.err_int = z(n); self.err_max = z(n)
        self.sat_time = z(n); self.energy = z((n, 2)); self.hr = z((n, 2))

    def _ref(self, th):
        c = self.c
        r = np.stack([c["A"] * np.sin(th), c["B"] * np.sin(2 * th), np.full_like(th, c["zL"])], -1)
        d1 = np.stack([c["A"] * np.cos(th), 2 * c["B"] * np.cos(2 * th), np.zeros_like(th)], -1)
        d2 = np.stack([-c["A"] * np.sin(th), -4 * c["B"] * np.sin(2 * th), np.zeros_like(th)], -1)
        return r, d1, d2

    def _cable_dirs(self, F, s):
        """Split the desired total cable force F between the two cables."""
        lam = np.interp(s, self.s_grid, self.lam_grid) * np.maximum(F[:, 2], 1e-3)
        F1 = s[:, None] * F + lam[:, None] * self.ex
        F2 = (1 - s)[:, None] * F - lam[:, None] * self.ex
        Fi = np.stack([F1, F2], 1)
        u = Fi / np.linalg.norm(Fi, axis=-1, keepdims=True)
        return Fi, u

    def reset_idx(self, idx, resample=True):
        c = self.c; k = len(idx)
        if k == 0:
            return
        if resample:
            new = self.sampler(k, self.rng)
            for key in self.sc:
                self.sc[key][idx] = new[key]
        th = self.sc["th0"][idx]
        r, _, _ = self._ref(th)
        s = np.full(k, 0.5)
        F = np.zeros((k, 3)); F[:, 2] = self.sc["mL"][idx] * G
        lam = np.interp(s, self.s_grid, self.lam_grid) * F[:, 2]
        Fi = np.stack([s[:, None] * F + lam[:, None] * self.ex, (1 - s)[:, None] * F - lam[:, None] * self.ex], 1)
        Tn = np.linalg.norm(Fi, axis=-1, keepdims=True); u = Fi / Tn
        self.p[idx] = r[:, None, :] + (c["l"] + Tn / c["kc"]) * u
        self.v[idx] = 0; self.pL[idx] = r; self.vL[idx] = 0
        self.f[idx] = Fi + c["mq"] * G * self.e3
        self.uf[idx] = u; self.integ[idx] = 0; self.turb[idx] = 0; self.iL[idx] = 0
        self.soc[idx] = self.sc["z0"][idx]
        ocv = np.interp(self.soc[idx].ravel(), OCV_Z, OCV_V).reshape(k, 2)
        self.Vt[idx] = ocv - 0.4; self.Vf[idx] = ocv - 0.4
        self.used[idx] = 0; self.energy[idx] = 0
        self.th[idx] = th; self.vref[idx] = 0; self.thd_prev[idx] = 0
        self.s[idx] = 0.5; self.s_tgt[idx] = 0.5; self.v_tgt[idx] = 0.6
        self.t[idx] = 0; self.dist[idx] = 0; self.err_int[idx] = 0; self.err_max[idx] = 0
        self.sat_time[idx] = 0; self.hr[idx] = 0.3

    # ---------------------------------------------------------------- physics
    def _wind(self, pos, k):
        """Wind velocity at positions pos (n,3) for entity k (0,1 = drones, 2 = payload)."""
        c = self.c
        shape = 0.5 * (np.tanh((pos[:, 0] + c["jet_hw"]) / c["jet_edge"]) - np.tanh((pos[:, 0] - c["jet_hw"]) / c["jet_edge"]))
        w = self.turb[:, k, :] * shape[:, None]
        w[:, 1] += self.sc["W"] * shape
        return w

    def _physics(self, acc):
        c = self.c; dt = c["dt"]; n = self.n; sc = self.sc
        # ---- manager outputs, rate limited
        self.s += np.clip(self.s_tgt - self.s, -c["s_rate"] * dt, c["s_rate"] * dt)
        self.vref += np.clip(self.v_tgt - self.vref, -c["a_max"] * dt, c["a_max"] * dt)
        # ---- reference
        r, d1, d2 = self._ref(self.th)
        nd1 = np.linalg.norm(d1, axis=-1)
        thd = self.vref / nd1
        thdd = np.clip((thd - self.thd_prev) / dt, -3.0, 3.0); self.thd_prev = thd
        vr = d1 * thd[:, None]
        ar = d2 * (thd ** 2)[:, None] + d1 * thdd[:, None]
        # ---- desired cable forces (feedforward) and formation set-points
        mLc = sc["mL"]
        eL = r - self.pL
        F = mLc[:, None] * (ar + G * self.e3)
        Fi, u = self._cable_dirs(F, self.s)
        self.uf += (u - self.uf) * (dt / c["tau_u"])
        self.uf /= np.linalg.norm(self.uf, axis=-1, keepdims=True)
        # payload feedback acts on the formation position: swing damping (pivot moves against the
        # payload's velocity error) plus slow integral action that removes steady offsets (e.g. wind)
        self.iL = np.clip(self.iL + c["ki_L"] * eL * dt, -c["iL_max"], c["iL_max"])
        off = self.iL.copy()
        off[:, :2] -= c["k_sw"] * (self.vL - vr)[:, :2]
        pd = r[:, None, :] + c["l"] * self.uf + off[:, None, :]
        # ---- drone position controller
        share = np.stack([self.s, 1 - self.s], 1)
        meff = (c["mq"] + share * mLc[:, None])[:, :, None]
        ep = pd - self.p
        ev = vr[:, None, :] - self.v
        self.integ = np.clip(self.integ + c["ki"] * meff * ep * dt * c["w_pos"] ** 2 * 0.15, -c["int_max"], c["int_max"])
        fcmd = (c["mq"] * (ar + G * self.e3))[:, None, :] + meff * (c["w_pos"] ** 2 * ep + 2 * c["zeta"] * c["w_pos"] * ev) + self.integ + Fi
        # ---- thrust limits: battery-voltage dependent magnitude, tilt limit, vertical priority
        Tmax = c["Tmax0"] * np.clip((self.Vt / c["V_ref"]) ** 2, 0.0, 1.0)
        self.hr += (Tmax - np.linalg.norm(fcmd, axis=-1) - self.hr) * (dt / c["tau_hr"])     # filtered thrust headroom
        fz = np.clip(fcmd[:, :, 2], 0.05, Tmax)
        hlim = np.minimum(np.sqrt(np.maximum(Tmax ** 2 - fz ** 2, 0.0)), fz * np.tan(c["tilt_max"]))
        hn = np.linalg.norm(fcmd[:, :, :2], axis=-1) + 1e-9
        sat = (fcmd[:, :, 2] > Tmax) | (hn > hlim)
        fcmd[:, :, :2] *= np.minimum(1.0, hlim / hn)[:, :, None]
        fcmd[:, :, 2] = fz
        self.f += (fcmd - self.f) * (dt / c["tau_f"])
        # ---- wind turbulence (Ornstein-Uhlenbeck per entity)
        sig = (sc["TI"] * sc["W"])[:, None, None]
        self.turb += -self.turb * (dt / c["turb_tau"]) + sig * np.sqrt(2 * dt / c["turb_tau"]) * self.rng.standard_normal((n, 3, 3))
        # ---- cables
        dlt = self.p - self.pL[:, None, :]
        dn = np.linalg.norm(dlt, axis=-1)
        nvec = dlt / dn[:, :, None]
        rate = np.einsum("nij,nij->ni", self.v - self.vL[:, None, :], nvec)
        stretch = dn - c["l"]
        T = np.where(stretch > 0, np.maximum(c["kc"] * stretch + c["cc"] * rate, 0.0), 0.0)
        Tv = T[:, :, None] * nvec
        # ---- drag
        acc_q = np.empty_like(self.p)
        for k in range(2):
            vrel = self.v[:, k, :] - self._wind(self.p[:, k, :], k)
            drag = -(c["c1q"] + c["c2q"] * np.linalg.norm(vrel, axis=-1))[:, None] * vrel
            acc_q[:, k, :] = (self.f[:, k, :] - Tv[:, k, :] + drag) / c["mq"]
        acc_q[:, :, 2] -= G
        vrelL = self.vL - self._wind(self.pL, 2)
        dragL = -(c["c1L"] + c["c2L"] * np.linalg.norm(vrelL, axis=-1))[:, None] * vrelL
        acc_L = (Tv.sum(1) + dragL) / sc["mL"][:, None]
        acc_L[:, 2] -= G
        self.v += acc_q * dt; self.p += self.v * dt
        self.vL += acc_L * dt; self.pL += self.vL * dt
        # ---- battery
        fn = np.linalg.norm(self.f, axis=-1)
        Pw = c["P0"] + c["kP"] * fn ** 1.5
        ocv = np.interp(self.soc.ravel(), OCV_Z, OCV_V).reshape(n, 2)
        R = sc["R0"] * (1 + 0.8 * np.exp(-np.maximum(self.soc, 0) / 0.10))
        disc = ocv ** 2 - 4 * R * Pw
        I = (ocv - np.sqrt(np.maximum(disc, 0.0))) / (2 * R)
        self.Vt = ocv - I * R
        self.soc -= I * dt / (3600.0 * sc["Q"])
        self.Vf += (self.Vt - self.Vf) * (dt / c["tau_V"])
        self.used += (Pw / 3.7) * dt / (3600.0 * 0.350)       # onboard coulomb proxy with nominal model
        self.energy += Pw * dt
        # ---- bookkeeping
        self.th += thd * dt; self.t += dt; self.dist += self.vref * dt
        e = np.linalg.norm(eL, axis=-1)
        self.err_int += e * dt; self.err_max = np.maximum(self.err_max, e)
        self.sat_time += sat.any(1) * dt
        acc["e"] += e; acc["fn"] += fn; acc["marg"] += (Tmax - fn); acc["prog"] += self.vref * dt
        acc["emax"] = np.maximum(acc["emax"], e)

    # ---------------------------------------------------------------- manager
    def obs(self, acc=None):
        c = self.c; n = self.n
        if acc is None:
            fn = np.linalg.norm(self.f, axis=-1); marg = c["Tmax0"] - fn; e = np.zeros(n)
        else:
            k = c["n_sub"]; fn = acc["fn"] / k; marg = acc["marg"] / k; e = acc["e"] / k
        z0_est = np.interp(self.sc["z0"].ravel(), OCV_Z, OCV_Z).reshape(n, 2)   # resting OCV read before take-off
        o = np.empty((n, self.n_obs))
        o[:, 0:2] = (self.Vf - 3.0) + 0.01 * self.rng.standard_normal((n, 2))   # 10 mV measurement noise
        o[:, 2:4] = fn / c["Tmax0"]
        o[:, 4:6] = marg / c["Tmax0"]
        o[:, 6] = np.sin(self.th); o[:, 7] = np.cos(self.th)
        o[:, 8] = np.sin(2 * self.th); o[:, 9] = np.cos(2 * self.th)
        o[:, 10] = self.vref / 1.5
        o[:, 11] = (self.s - 0.5) * 2
        o[:, 12] = e / 0.1
        o[:, 13:15] = self.integ[:, :, 1] / 0.1
        o[:, 15:17] = self.used
        o[:, 17:19] = z0_est
        return o

    def step(self, s_tgt, v_tgt, auto_reset=True):
        """One manager step (n_sub physics steps). Returns obs, reward, done, info."""
        c = self.c; n = self.n
        self.s_tgt = np.clip(s_tgt, c["s_min"], c["s_max"])
        self.v_tgt = np.clip(v_tgt, c["v_min"], c["v_max"])
        acc = dict(e=np.zeros(n), fn=np.zeros((n, 2)), marg=np.zeros((n, 2)), prog=np.zeros(n), emax=np.zeros(n))
        for _ in range(c["n_sub"]):
            self._physics(acc)
        e_mean = acc["e"] / c["n_sub"]
        # ---- termination
        # supervisor lands the team when a pack is below cut-off voltage or a drone has no thrust headroom left
        lowV = (self.Vf < c["V_cut"]).any(1) | (self.soc < 0.03).any(1)
        nohr = (self.hr < c["hr_min"]).any(1)
        depleted = lowV | nohr
        sep = np.linalg.norm(self.p[:, 0] - self.p[:, 1], axis=-1)
        out = (np.abs(self.p[:, :, 0]) > c["X"]).any(1) | (np.abs(self.p[:, :, 1]) > c["Y"]).any(1) | (self.p[:, :, 2] > c["Z"]).any(1)
        crash = (self.p[:, :, 2] < 0.3).any(1) | (self.pL[:, 2] < 0.15) | (sep < 0.18) | (acc["emax"] > 0.5) | out
        crash |= ~np.isfinite(self.p).all((1, 2))
        timeout = self.t >= c["t_max"]
        done = depleted | crash | timeout
        # ---- reward: metres of payload transport, tracking-quality penalty, crash penalty
        rew = acc["prog"] - 0.4 * np.clip((e_mean - 0.06) / 0.10, 0.0, 3.0) * (c["n_sub"] * c["dt"])
        rew = rew - 20.0 * crash
        info = dict(depleted=depleted & ~crash, crash=crash, timeout=timeout & ~crash & ~depleted,
                    dist=self.dist.copy(), t=self.t.copy(), err_mean=self.err_int / np.maximum(self.t, 1e-6),
                    err_max=self.err_max.copy(), soc=self.soc.copy(), Vf=self.Vf.copy(),
                    sat_time=self.sat_time.copy(), energy=self.energy.copy(), nohr=nohr & ~lowV & ~crash)
        o = self.obs(acc)
        if auto_reset and done.any():
            idx = np.nonzero(done)[0]
            self.reset_idx(idx)
            o[idx] = self.obs()[idx]
        return o, rew, done, info


# ------------------------------------------------------------------ rollouts
def rollout(policy, kind="matched", wind=0.0, n=64, seed=0, record=None, **over):
    """Run each environment once until it terminates. policy(obs, sim) -> (s_tgt, v_tgt)."""
    sampler = lambda k, rng: sample_scenarios(k, rng, kind, wind)
    sim = Sim(n, seed=seed, sampler=sampler, **over)
    o = sim.obs()
    alive = np.ones(n, bool)
    res = dict(dist=np.zeros(n), t=np.zeros(n), ret=np.zeros(n), crash=np.zeros(n, bool), depleted=np.zeros(n, bool),
               err_mean=np.zeros(n), err_max=np.zeros(n), soc_end=np.zeros((n, 2)), sat_time=np.zeros(n), nohr=np.zeros(n, bool),
               energy=np.zeros((n, 2)))
    trace = [] if record is not None else None
    while alive.any():
        s_t, v_t = policy(o, sim)
        o, r, d, info = sim.step(s_t, v_t, auto_reset=False)
        res["ret"] += r * alive
        if trace is not None:
            i = record
            trace.append([sim.t[i], sim.s[i], sim.vref[i], sim.Vf[i, 0], sim.Vf[i, 1], sim.soc[i, 0], sim.soc[i, 1],
                          *sim.p[i].ravel(), *sim.pL[i], *np.linalg.norm(sim.f[i], axis=-1), sim.th[i], float(alive[i])])
        fin = d & alive
        if fin.any():
            for k in ("dist", "t", "err_mean", "err_max", "sat_time"):
                res[k][fin] = info[k][fin]
            res["crash"][fin] = info["crash"][fin]; res["depleted"][fin] = info["depleted"][fin]; res["nohr"][fin] = info["nohr"][fin]
            res["soc_end"][fin] = info["soc"][fin]; res["energy"][fin] = info["energy"][fin]
            alive &= ~d
            # park finished environments so they stay numerically quiet
            sim.reset_idx(np.nonzero(fin)[0], resample=False)
            sim.sc["W"][fin] = 0.0
        if trace is not None and not alive[record]:
            trace = trace  # keep
    if record is not None:
        res["trace"] = np.array(trace)
    res["sc"] = sim.sc
    return res
