"""Two drones + cable-suspended payload in MuJoCo, vectorised over N environments.

Layers (all inside this class):
  manager interface  10 Hz : step(share_target, speed_target) -> observation, reward, done, info
  formation control 125 Hz : cable-force allocation, swing damping, drone position set-points
  flight control    250 Hz : attitude control, motor mixing, motor lag, voltage-limited thrust
  battery           250 Hz : one 350 mAh flight pack per drone (the marker pack is dead mass)
  physics           250 Hz : MuJoCo (rigid bodies, cables as length-limited tendons)
"""
import numpy as np
from . import params, model, battery, wind, formation, lowlevel as ll, path as pth
from .batchsim import BatchSim

G = ll.G


def sample_scenarios(n, rng, c, kind="random", wind_speed=None, payload=None):
    """Per-environment physical parameters. Index 0 = drone on +x, 1 = drone on -x."""
    b = c["battery"]; s = c["scenarios"]
    sc = dict(Q=np.full((n, 2), b["capacity_ah"]), R0=np.full((n, 2), b["r0"]), z0=np.full((n, 2), 1.0),
              mL=np.full(n, c["payload"]["mass"]), W=np.zeros(n), TI=np.full(n, 0.15),
              th0=rng.uniform(0, 2 * np.pi, n))
    if kind == "random":                      # training / tuning distribution
        sc["Q"] = rng.uniform(*s["capacity_ah"], (n, 2))
        sc["R0"] = rng.uniform(*s["r0"], (n, 2))
        sc["z0"] = rng.uniform(*s["soc0"], (n, 2))
        sc["mL"] = rng.uniform(*s["payload"], n)
        sc["W"] = np.where(rng.random(n) < s["p_no_wind"], 0.0, rng.uniform(*s["wind"], n))
        sc["TI"] = rng.uniform(*s["turb"], n)
    elif kind == "matched":                   # two new, full packs
        pass
    elif kind == "soc":                       # one flight pack starts at 70 %
        sc["z0"][:, 1] = 0.70
    elif kind == "aged":                      # one aged flight pack
        sc["R0"][:, 1] = b["r0_aged"]; sc["Q"][:, 1] = b["capacity_aged_ah"]
    elif kind == "aged_soc":                  # aged pack is full, healthy pack starts at 75 %
        sc["R0"][:, 1] = b["r0_aged"]; sc["Q"][:, 1] = b["capacity_aged_ah"]; sc["z0"][:, 0] = 0.75
    else:
        raise ValueError(kind)
    if kind != "random":                      # which side the weaker drone flies on is random
        flip = rng.random(n) < 0.5
        for k in ("Q", "R0", "z0"):
            sc[k][flip] = sc[k][flip][:, ::-1]
    if wind_speed is not None:
        sc["W"] = np.full(n, float(wind_speed))
    if payload is not None:
        sc["mL"] = np.full(n, float(payload))
    return sc


class PairEnv:
    n_obs = 19
    n_act = 2

    def __init__(self, n, seed=0, sampler=None, cfg=None, nthread=None, **over):
        self.c = c = cfg or params.load(**over)
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.sampler = sampler or (lambda k, rng: sample_scenarios(k, rng, c, "random"))
        self.sim = BatchSim(model.pair_xml(c), n, nthread=nthread, per_env_models=True)
        self.b_cf = [self.sim.body_id("cf0"), self.sim.body_id("cf1")]; self.b_pl = self.sim.body_id("payload")
        self.mq = params.drone_mass(c)
        self.gains = ll.Gains(c); self.mix = ll.Mixer(c)
        self.table = formation.lam_table(c["cable"]["length"], c["path"]["d_sep"])
        self.hook = np.array([0.0, 0.0, -c["drone"]["hook_z"]])       # drone origin relative to its cable hook
        self.dt = c["sim"]["dt"]; self.odiv = c["sim"]["outer_div"]; self.mdiv = c["sim"]["mgr_div"]
        self.dt_mgr = self.dt * self.mdiv
        self.tilt_max = np.deg2rad(c["drone"]["tilt_max_deg"])
        self.sc = self.sampler(n, self.rng)
        z = np.zeros
        self.fm = z((n, 2, 4)); self.nu = z((n, 2, 4)); self.fcmd = z((n, 2, 3))
        self.w_prev = z((n, 2, 3)); self.wdot = z((n, 2, 3))
        self.soc = z((n, 2)); self.Vt = z((n, 2)); self.Vf = z((n, 2)); self.used = z((n, 2)); self.energy = z((n, 2))
        self.th = z(n); self.vref = z(n); self.thd_prev = z(n); self.s = z(n); self.s_tgt = z(n); self.v_tgt = z(n)
        self.integ = z((n, 2, 3)); self.uf = z((n, 2, 3)); self.iL = z((n, 3)); self.turb = z((n, 3, 3))
        self.hr = z((n, 2)); self.t = z(n); self.dist = z(n); self.err_int = z(n); self.err_max = z(n); self.sat_time = z(n)
        self.xfrc = z((n, self.sim.nbody, 6))
        self.eL = z((n, 3)); self.k = 0
        self.reset_idx(np.arange(n), resample=False)

    # ------------------------------------------------------------------ state access
    @property
    def p(self): return self.sim.qpos[:, :14].reshape(self.n, 2, 7)[:, :, :3]
    @property
    def quat(self): return self.sim.qpos[:, :14].reshape(self.n, 2, 7)[:, :, 3:]
    @property
    def v(self): return self.sim.qvel[:, :12].reshape(self.n, 2, 6)[:, :, :3]
    @property
    def w(self): return self.sim.qvel[:, :12].reshape(self.n, 2, 6)[:, :, 3:]
    @property
    def pL(self): return self.sim.qpos[:, 14:17]
    @property
    def vL(self): return self.sim.qvel[:, 12:15]

    def tensions(self):
        """Cable tensions (n, 2) from the tendon limit-force sensors, and the vertical share of drone 0."""
        T = np.abs(self.sim.sensordata[:, :2])
        d = self.p - self.pL[:, None, :]
        nz = d[:, :, 2] / np.linalg.norm(d, axis=-1)
        vert = T * nz
        return T, vert[:, 0] / np.maximum(vert.sum(1), 1e-9)

    # ------------------------------------------------------------------ reset
    def reset_idx(self, idx, resample=True):
        c = self.c; k = len(idx)
        if k == 0:
            return
        if resample:
            new = self.sampler(k, self.rng)
            for key in self.sc:
                self.sc[key][idx] = new[key]
        mL = self.sc["mL"][idx]
        r = c["payload"]["radius"]
        self.sim.set_body_mass(idx, "payload", mL, np.repeat((0.4 * mL * r * r)[:, None], 3, 1))
        th = self.sc["th0"][idx]
        ref, _, _ = pth.ref(th, c)
        s = np.full(k, 0.5)
        F = np.zeros((k, 3)); F[:, 2] = mL * G
        Fi, u = formation.cable_forces(F, s, self.table)
        st = self.sim.state
        st[idx] = 0.0
        qpos = np.zeros((k, 21)); qpos[:, 3] = 1.0; qpos[:, 10] = 1.0; qpos[:, 17] = 1.0
        pd = ref[:, None, :] + c["cable"]["length"] * u + self.hook
        qpos[:, 0:3] = pd[:, 0]; qpos[:, 7:10] = pd[:, 1]; qpos[:, 14:17] = ref
        st[idx, 1:22] = qpos
        f0 = Fi + self.mq * G * ll.E3
        self.fcmd[idx] = f0
        self.fm[idx] = (np.linalg.norm(f0, axis=-1) / 4.0)[:, :, None]
        self.nu[idx] = np.sqrt(self.fm[idx])
        self.w_prev[idx] = 0; self.wdot[idx] = 0
        self.uf[idx] = u; self.integ[idx] = 0; self.iL[idx] = 0; self.turb[idx] = 0
        self.soc[idx] = self.sc["z0"][idx]
        _, V = battery.load(self.soc[idx], battery.power(self.fm[idx], c), self.sc["R0"][idx], c)
        self.Vt[idx] = V; self.Vf[idx] = V
        self.hr[idx] = 4 * battery.f_motor_max(V, c) - np.linalg.norm(f0, axis=-1)
        self.used[idx] = 0; self.energy[idx] = 0
        self.th[idx] = th; self.vref[idx] = 0; self.thd_prev[idx] = 0
        self.s[idx] = 0.5; self.s_tgt[idx] = 0.5; self.v_tgt[idx] = 0.6
        self.t[idx] = 0; self.dist[idx] = 0; self.err_int[idx] = 0; self.err_max[idx] = 0; self.sat_time[idx] = 0
        self.eL[idx] = 0

    # ------------------------------------------------------------------ formation + position loop
    def _outer(self):
        c = self.c; k = c["control"]; mg = c["manager"]; dt = self.dt * self.odiv; sc = self.sc
        self.s += np.clip(self.s_tgt - self.s, -mg["s_rate"] * dt, mg["s_rate"] * dt)
        self.vref += np.clip(self.v_tgt - self.vref, -mg["a_max"] * dt, mg["a_max"] * dt)
        r, d1, d2 = pth.ref(self.th, c)
        thd = self.vref / np.linalg.norm(d1, axis=-1)
        thdd = np.clip((thd - self.thd_prev) / dt, -3.0, 3.0); self.thd_prev = thd
        vr = d1 * thd[:, None]
        ar = d2 * (thd ** 2)[:, None] + d1 * thdd[:, None]
        p, v, pL, vL = self.p, self.v, self.pL, self.vL
        mL = sc["mL"]
        # cable forces wanted on the payload (feedforward) and the cable directions that deliver them
        F = mL[:, None] * (ar + G * ll.E3)
        Fi, u = formation.cable_forces(F, self.s, self.table)
        self.uf += (u - self.uf) * (dt / (k["tau_u"] + dt))
        self.uf /= np.linalg.norm(self.uf, axis=-1, keepdims=True)
        # payload feedback acts on the formation position: swing damping (the formation moves against
        # the payload's velocity error) plus slow integral action that removes steady offsets (wind)
        eL = r - pL
        self.iL = np.clip(self.iL + k["ki_L"] * eL * dt, -k["iL_max"], k["iL_max"])
        off = self.iL.copy()
        off[:, :2] -= k["k_sw"] * (vL - vr)[:, :2]
        pd = r[:, None, :] + c["cable"]["length"] * self.uf + off[:, None, :] + self.hook
        # drone position loop
        share = np.stack([self.s, 1 - self.s], 1)
        meff = (self.mq + share * mL[:, None])[:, :, None]
        ep = pd - p; ev = vr[:, None, :] - v
        self.integ = np.clip(self.integ + k["ki"] * meff * ep * dt * k["w_pos"] ** 2 * 0.15, -k["int_max"], k["int_max"])
        f = (self.mq * (ar + G * ll.E3))[:, None, :] + meff * (k["w_pos"] ** 2 * ep + 2 * k["z_pos"] * k["w_pos"] * ev) + self.integ + Fi
        Tmax = 4 * battery.f_motor_max(self.Vt, c)
        self.hr += (Tmax - np.linalg.norm(f, axis=-1) - self.hr) * (dt / c["supervisor"]["tau_hr"])
        self.fcmd, sat = ll.limit_thrust(f, Tmax, self.tilt_max)
        # bookkeeping
        self.th += thd * dt; self.t += dt; self.dist += self.vref * dt
        e = np.linalg.norm(eL, axis=-1)
        self.eL = eL
        self.err_int += e * dt; self.err_max = np.maximum(self.err_max, e)
        self.sat_time += sat.any(1) * dt
        a = self._acc
        a["e"] += e; a["emax"] = np.maximum(a["emax"], e); a["prog"] += self.vref * dt; a["n_o"] += 1

    # ------------------------------------------------------------------ flight control + physics (every step)
    def _inner(self):
        c = self.c; dt = self.dt; sc = self.sc; d = c["drone"]
        w = self.w
        self.wdot += ((w - self.w_prev) / dt - self.wdot) * (dt / (self.gains.acc_tau + dt)); self.w_prev = w.copy()
        fmax = battery.f_motor_max(self.Vt, c)
        T, tau = ll.attitude_control(ll.quat_to_R(self.quat), w, self.wdot, self.fcmd, self.gains)
        f4 = self.mix(T, tau, fmax)
        self.nu += (np.sqrt(f4) - self.nu) * (dt / d["tau_motor"])
        self.fm = np.minimum(self.nu ** 2, fmax[:, :, None])
        # battery
        P = battery.power(self.fm, c)
        I, self.Vt = battery.load(self.soc, P, sc["R0"], c)
        self.soc -= I * dt / (3600.0 * sc["Q"])
        self.Vf += (self.Vt - self.Vf) * (dt / c["battery"]["tau_v"])
        self.used += (P / 3.7) * dt / (3600.0 * c["battery"]["capacity_ah"])     # onboard estimate, nominal pack
        self.energy += P * dt
        # wind and drag
        if self._windy:
            wind.turb_step(self.turb, (sc["TI"] * sc["W"])[:, None, None], dt, self.rng, c)
        for j in range(2):
            vrel = self.v[:, j] - wind.wind_at(self.p[:, j], sc["W"], self.turb[:, j], c)
            self.xfrc[:, self.b_cf[j], :3] = wind.drag(vrel, d["drag"])
        vrel = self.vL - wind.wind_at(self.pL, sc["W"], self.turb[:, 2], c)
        self.xfrc[:, self.b_pl, :3] = wind.drag(vrel, c["payload"]["drag"])
        self.sim.step(self.fm.reshape(self.n, 8), self.xfrc)
        a = self._acc
        fn = self.fm.sum(-1)
        a["fn"] += fn; a["marg"] += 4 * fmax - fn

    # ------------------------------------------------------------------ manager interface
    def obs(self, acc=None):
        c = self.c; n = self.n; fm_max = 4 * c["drone"]["f_motor_max"]
        if acc is None:
            fn = self.fm.sum(-1); marg = 4 * battery.f_motor_max(self.Vt, c) - fn; e = np.zeros(n)
        else:
            fn = acc["fn"] / self.mdiv; marg = acc["marg"] / self.mdiv; e = acc["e"] / max(acc["n_o"], 1)
        o = np.empty((n, self.n_obs))
        o[:, 0:2] = (self.Vf - 3.0) + 0.01 * self.rng.standard_normal((n, 2))      # 10 mV measurement noise
        o[:, 2:4] = fn / fm_max
        o[:, 4:6] = marg / fm_max
        o[:, 6] = np.sin(self.th); o[:, 7] = np.cos(self.th)
        o[:, 8] = np.sin(2 * self.th); o[:, 9] = np.cos(2 * self.th)
        o[:, 10] = self.vref / 1.5
        o[:, 11] = (self.s - 0.5) * 2
        o[:, 12] = e / 0.1
        o[:, 13:15] = self.integ[:, :, 1] / 0.1          # cross-wind correction built up by each drone
        o[:, 15:17] = self.used                          # charge used, nominal-model coulomb count
        o[:, 17:19] = self.sc["z0"]                      # charge estimate from resting voltage before take-off
        return o

    def step(self, s_tgt, v_tgt, auto_reset=True):
        """One manager step (0.1 s). Returns obs, reward, done, info."""
        c = self.c; n = self.n; mg = c["manager"]; sv = c["supervisor"]; rw = c["reward"]; ar = c["arena"]
        self.s_tgt = np.clip(s_tgt, mg["s_min"], mg["s_max"])
        self.v_tgt = np.clip(v_tgt, mg["v_min"], mg["v_max"])
        self._acc = acc = dict(e=np.zeros(n), fn=np.zeros((n, 2)), marg=np.zeros((n, 2)), prog=np.zeros(n),
                               emax=np.zeros(n), n_o=0)
        self._windy = bool((self.sc["W"] > 0).any())
        for _ in range(self.mdiv):
            if self.k % self.odiv == 0:
                self._outer()
            self._inner()
            self.k += 1
        e_mean = acc["e"] / max(acc["n_o"], 1)
        p = self.p; pL = self.pL
        # supervisor: land the team when a pack is at cut-off voltage or a drone has no thrust headroom left
        lowV = (self.Vf < c["battery"]["v_cut"]).any(1) | (self.soc < c["battery"]["soc_min"]).any(1)
        nohr = (self.hr < sv["hr_min"]).any(1)
        depleted = lowV | nohr
        sep = np.linalg.norm(p[:, 0] - p[:, 1], axis=-1)
        out = (np.abs(p[:, :, 0]) > ar["x"]).any(1) | (np.abs(p[:, :, 1]) > ar["y"]).any(1) | (p[:, :, 2] > ar["z"]).any(1)
        crash = (p[:, :, 2] < sv["z_min"]).any(1) | (pL[:, 2] < sv["payload_z_min"]) | (sep < sv["sep_min"]) \
            | (acc["emax"] > sv["err_max"]) | out | ~np.isfinite(self.sim.state).all(1)
        timeout = self.t >= c["sim"]["t_max"]
        done = depleted | crash | timeout
        rew = acc["prog"] - rw["err_weight"] * np.clip((e_mean - rw["err_free"]) / rw["err_scale"], 0.0, 3.0) * self.dt_mgr
        rew = rew - rw["crash"] * crash
        info = dict(depleted=depleted & ~crash, crash=crash, timeout=timeout & ~crash & ~depleted,
                    nohr=nohr & ~lowV & ~crash, dist=self.dist.copy(), t=self.t.copy(),
                    err_mean=self.err_int / np.maximum(self.t, 1e-6), err_max=self.err_max.copy(),
                    soc=self.soc.copy(), Vf=self.Vf.copy(), sat_time=self.sat_time.copy(), energy=self.energy.copy())
        o = self.obs(acc)
        if auto_reset and done.any():
            idx = np.nonzero(done)[0]
            self.reset_idx(idx)
            o[idx] = self.obs()[idx]
        return o, rew, done, info


def rollout(policy, kind="matched", wind_speed=0.0, payload=None, n=16, seed=0, record=None, cfg=None, nthread=None, **over):
    """Fly each environment once until it lands or crashes. policy(obs, env) -> (share_target, speed_target)."""
    c = cfg or params.load(**over)
    sampler = lambda k, rng: sample_scenarios(k, rng, c, kind, wind_speed, payload)
    env = PairEnv(n, seed=seed, sampler=sampler, cfg=c, nthread=nthread)
    o = env.obs()
    alive = np.ones(n, bool)
    res = dict(dist=np.zeros(n), t=np.zeros(n), ret=np.zeros(n), crash=np.zeros(n, bool), depleted=np.zeros(n, bool),
               nohr=np.zeros(n, bool), err_mean=np.zeros(n), err_max=np.zeros(n), soc_end=np.zeros((n, 2)),
               sat_time=np.zeros(n), energy=np.zeros((n, 2)))
    trace = []
    while alive.any():
        s_t, v_t = policy(o, env)
        o, r, d, info = env.step(s_t, v_t, auto_reset=False)
        res["ret"] += r * alive
        if record is not None and alive[record]:
            i = record
            T, share = env.tensions()
            trace.append([env.t[i], env.s[i], env.vref[i], env.Vf[i, 0], env.Vf[i, 1], env.soc[i, 0], env.soc[i, 1],
                          *env.p[i].ravel(), *env.pL[i], *env.fm[i].sum(-1), env.th[i], share[i], *T[i]])
        fin = d & alive
        if fin.any():
            for k in ("dist", "t", "err_mean", "err_max", "sat_time"):
                res[k][fin] = info[k][fin]
            for k in ("crash", "depleted", "nohr"):
                res[k][fin] = info[k][fin]
            res["soc_end"][fin] = info["soc"][fin]; res["energy"][fin] = info["energy"][fin]
            alive &= ~d
        if d.any():                       # park finished environments so they stay numerically quiet
            idx = np.nonzero(d)[0]
            env.reset_idx(idx, resample=False)
            env.sc["W"][idx] = 0.0
            o[idx] = env.obs()[idx]
    if record is not None:
        res["trace"] = np.array(trace)
        res["trace_cols"] = ["t", "share_cmd", "speed", "V0", "V1", "soc0", "soc1", "p0x", "p0y", "p0z", "p1x", "p1y", "p1z",
                             "pLx", "pLy", "pLz", "thrust0", "thrust1", "phase", "share_meas", "tension0", "tension1"]
    res["sc"] = env.sc
    return res
