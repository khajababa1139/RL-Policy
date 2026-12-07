"""Delivery task: two drones pick a cable-suspended load up, carry it to a goal, set it down, and repeat
until the first flight pack is exhausted.  Vectorised over N environments (MuJoCo on CPU threads).

    policy (25 Hz)        action in configuration space -> cfload.team.Team (same code as on the ground PC)
    set-points (125 Hz)   position, velocity, acceleration per drone; delayed, then tracked by a position controller
                          that knows nothing about the cable or the payload (its integrator takes up the load)
    flight control (250 Hz), battery, wind, physics: as in cfload.env

An episode ends when
    the policy stops the mission with the payload on the floor            -> "stopped"   (no penalty)
    a pack reaches cut-off / a drone runs out of thrust, payload grounded  -> "safe_end"  (no penalty)
    the same happens with the payload in the air                           -> "fail_air"  (penalty)
    a drone crashes, the drones touch, or anything leaves the pit          -> "crash"     (penalty)
"""
import numpy as np
from . import params, model, battery, wind, lowlevel as ll
from .batchsim import BatchSim
from .team import Team, N_ACT, N_OBS

G = ll.G
N_PRIV = 15
KINDS = ("matched", "soc", "aged", "aged_soc")


def sample_delivery(n, rng, c, kind="random", wind_speed=None, payload=None):
    """Per-environment scenario. Index 0 / 1 = the two drones."""
    b = c["battery"]; s = c["scenarios"]; lw = c["lowlevel"]; w = c["wind"]; tk = c["task"]
    U = rng.uniform
    sc = dict(Q=np.full((n, 2), b["capacity_ah"]), R0=np.full((n, 2), b["r0"]), z0=np.full((n, 2), 1.0),
              cap=np.ones((n, 2)), tb=np.ones((n, 2)), mL=np.full(n, c["payload"]["mass"]),
              W=np.zeros(n), TI=np.full(n, 0.15), xc=np.zeros(n), hw=np.full(n, float(np.mean(w["half_width"]))),
              ztop=np.full(n, 2.2), wp=np.full(n, lw["w_pos"]), zp=np.full(n, lw["z_pos"]), ki=np.full(n, lw["ki"]),
              delay=np.full(n, 2), A=np.tile([-1.4, 0.0], (n, 1)), B=np.tile([1.4, 0.0], (n, 1)), psi0=np.zeros(n))
    if kind == "random":
        sc["Q"] = U(*s["capacity_ah"], (n, 2)); sc["R0"] = U(*s["r0"], (n, 2)); sc["z0"] = U(*s["soc0"], (n, 2))
        mm = rng.random(n) < s["p_mismatch"]                  # one pack drawn from the aged range
        j = rng.integers(0, 2, n); i = np.nonzero(mm)[0]
        sc["R0"][i, j[i]] = U(*s["r0_aged"], len(i)); sc["Q"][i, j[i]] = U(*s["capacity_aged_ah"], len(i))
        sc["cap"] = U(*s["cap_scale"], (n, 2))
        sc["tb"] = 1.0 + U(-1, 1, (n, 2)) * c["noise"]["thrust_bias"]
        sc["mL"] = U(*s["payload"], n)
        sc["W"] = np.where(rng.random(n) < s["p_no_wind"], 0.0, U(*s["wind"], n))
        sc["TI"] = U(*s["turb"], n); sc["xc"] = U(*w["xc"], n); sc["hw"] = U(*w["half_width"], n); sc["ztop"] = U(*w["z_top"], n)
        sc["wp"] = U(*lw["w_pos_range"], n); sc["zp"] = U(*lw["z_pos_range"], n); sc["ki"] = U(*lw["ki_range"], n)
        sc["delay"] = rng.integers(lw["delay_steps"][0], lw["delay_steps"][1] + 1, n)
        bx, by = tk["start_box"]
        A = np.stack([U(-bx, bx, n), U(-by, by, n)], 1)
        cross = rng.random(n) < s["p_cross"]
        A[cross, 0] = np.where(rng.random(cross.sum()) < 0.5, -1, 1) * U(0.8, bx, cross.sum())
        B = np.stack([-np.sign(A[:, 0]) * U(0.8, bx, n), U(-by, by, n)], 1)      # crossing legs: other side of the pit
        Bf = np.stack([U(-bx, bx, n), U(-by, by, n)], 1)                          # other legs: any point far enough away
        for _ in range(10):
            near = np.linalg.norm(Bf - A, axis=1) < tk["min_leg"]
            if not near.any(): break
            Bf[near] = np.stack([U(-bx, bx, near.sum()), U(-by, by, near.sum())], 1)
        near = np.linalg.norm(Bf - A, axis=1) < tk["min_leg"]
        Bf[near] = np.stack([-np.sign(A[near, 0] + 1e-9) * bx, -A[near, 1]], 1)
        B = np.where(cross[:, None], B, Bf)
        sc["A"] = A; sc["B"] = B; sc["psi0"] = U(0, 2 * np.pi, n)
    elif kind == "matched":
        pass
    elif kind == "soc":
        sc["z0"][:, 1] = 0.70
    elif kind == "aged":
        sc["R0"][:, 1] = b["r0_aged"]; sc["Q"][:, 1] = b["capacity_aged_ah"]
    elif kind == "aged_soc":
        sc["R0"][:, 1] = b["r0_aged"]; sc["Q"][:, 1] = b["capacity_aged_ah"]; sc["z0"][:, 0] = 0.75
    else:
        raise ValueError(kind)
    if kind != "random":
        flip = rng.random(n) < 0.5                            # which drone is the weaker one
        for k in ("Q", "R0", "z0"):
            sc[k][flip] = sc[k][flip][:, ::-1]
        sc["A"][:, 1] = sc["B"][:, 1] = U(-0.6, 0.6, n)       # straight across the pit at a random y
        sc["psi0"] = U(0, 2 * np.pi, n)
        sc["xc"][:] = 0.0; sc["hw"][:] = 0.4; sc["ztop"][:] = 2.2
    if wind_speed is not None:
        sc["W"] = np.full(n, float(wind_speed))
    if payload is not None:
        sc["mL"] = np.full(n, float(payload))
    return sc


class DeliveryEnv:
    n_act = N_ACT
    n_obs = N_OBS
    n_priv = N_PRIV

    def __init__(self, n, seed=0, cfg=None, sampler=None, nthread=None, battery_obs="forecast", **over):
        self.c = c = cfg or params.load_delivery(**over)
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.sampler = sampler or (lambda k, rng: sample_delivery(k, rng, c, "random"))
        self.sim = BatchSim(model.delivery_xml(c), n, nthread=nthread, per_env_models=True)
        self.b_cf = [self.sim.body_id("cf0"), self.sim.body_id("cf1")]; self.b_pl = self.sim.body_id("payload")
        self.team = Team(n, c, battery_obs)
        self.mq = params.drone_mass(c)
        self.gains = ll.Gains(c); self.mix = ll.Mixer(c)
        self.dt = c["sim"]["dt"]; self.odiv = c["sim"]["outer_div"]; self.pdiv = c["sim"]["policy_div"]
        self.dt_o = self.dt * self.odiv; self.dt_p = self.dt * self.pdiv
        self.tilt_max = np.deg2rad(c["drone"]["tilt_max_deg"])
        self.rad = c["payload"]["radius"]; self.zg = self.rad + c["task"]["ground_eps"]
        self.K = c["lowlevel"]["delay_steps"][1] + 1
        self.sc = self.sampler(n, self.rng)
        z = np.zeros
        self.fm = z((n, 2, 4)); self.nu = z((n, 2, 4)); self.fcmd = z((n, 2, 3))
        self.w_prev = z((n, 2, 3)); self.wdot = z((n, 2, 3)); self.integ = z((n, 2, 3))
        self.soc = z((n, 2)); self.Vt = z((n, 2)); self.Vf = z((n, 2)); self.energy = z((n, 2)); self.hr = z((n, 2))
        self.turb = z((n, 3, 3)); self.xfrc = z((n, self.sim.nbody, 6))
        self.buf = z((n, self.K, 2, 9)); self.kb = 0
        self.goal = z((n, 2)); self.start = z((n, 2)); self.trips = np.zeros(n, int)
        self.armed = np.zeros(n, bool); self.dwell = np.zeros(n, int); self.g_prev = np.ones(n, bool)
        self.vz_prev = z(n); self.phi = z(n); self.gtime = z(n)
        self.t = z(n); self.sat_time = z(n); self.vmin = z(n); self.ret = z(n); self.t_air = z(n)
        self.k = 0; self.m = None; self.tap = None
        self.reset_idx(np.arange(n), resample=False)
        self.m = self._measure(self.Vt, self.fm.sum(-1))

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
        """Cable tensions (n, 2) and the measured vertical share of drone 0 (nan when the cables are slack)."""
        T = np.abs(self.sim.sensordata[:, :2])
        d = self.p - self.pL[:, None, :]
        vert = T * d[:, :, 2] / np.linalg.norm(d, axis=-1)
        tot = vert.sum(1)
        return T, np.where(tot > 1e-3, vert[:, 0] / np.maximum(tot, 1e-9), np.nan)

    def _phi(self):
        dh = np.linalg.norm(self.pL[:, :2] - self.goal, axis=1)
        h = np.maximum(self.pL[:, 2] - self.rad, 0.0)
        return -(dh + 0.7 * np.clip(1.0 - dh / 0.3, 0.0, 1.0) * h), dh

    # ------------------------------------------------------------------ reset
    def reset_idx(self, idx, resample=True):
        c = self.c; k = len(idx)
        if k == 0:
            return
        if resample:
            new = self.sampler(k, self.rng)
            for key in self.sc:
                self.sc[key][idx] = new[key]
        sc = self.sc
        mL = sc["mL"][idx]
        self.sim.set_body_mass(idx, "payload", mL, np.repeat((0.4 * mL * self.rad ** 2)[:, None], 3, 1))
        t = c["team"]; l = c["cable"]["length"]; b0 = np.deg2rad(t["beta_init_deg"])
        A = sc["A"][idx]; psi = sc["psi0"][idx]
        pL = np.concatenate([A, np.full((k, 1), self.rad - 0.0006)], 1)
        ax = np.stack([np.cos(psi), np.sin(psi), np.zeros(k)], 1)
        base = pL + np.array([0, 0, -0.02 + l * np.cos(b0) - c["drone"]["hook_z"]])
        p = np.stack([base + l * np.sin(b0) * ax, base - l * np.sin(b0) * ax], 1)
        st = self.sim.state; st[idx] = 0.0
        qpos = np.zeros((k, 21)); qpos[:, 3] = 1.0; qpos[:, 10] = 1.0; qpos[:, 17] = 1.0
        qpos[:, 0:3] = p[:, 0]; qpos[:, 7:10] = p[:, 1]; qpos[:, 14:17] = pL
        st[idx, 1:22] = qpos
        self.fm[idx] = self.mq * G / 4.0; self.nu[idx] = np.sqrt(self.fm[idx])
        self.fcmd[idx] = np.array([0.0, 0.0, self.mq * G])
        self.w_prev[idx] = 0; self.wdot[idx] = 0; self.integ[idx] = 0; self.turb[idx] = 0
        self.soc[idx] = sc["z0"][idx]
        _, V = battery.load(self.soc[idx], battery.power(self.fm[idx], c), sc["R0"][idx], c)
        self.Vt[idx] = V; self.Vf[idx] = V
        self.hr[idx] = 4 * battery.f_motor_max(V, c) * sc["cap"][idx] - self.mq * G
        self.energy[idx] = 0
        self.team.reset(idx, p, pL, V)
        self.buf[idx] = 0.0; self.buf[idx, :, :, :3] = self.team.p_sp[idx][:, None]
        self.start[idx] = A; self.goal[idx] = sc["B"][idx]; self.trips[idx] = 0
        self.armed[idx] = False; self.dwell[idx] = 0; self.g_prev[idx] = True; self.vz_prev[idx] = 0; self.gtime[idx] = 1.0
        self.t[idx] = 0; self.sat_time[idx] = 0; self.vmin[idx] = V.min(1); self.ret[idx] = 0; self.t_air[idx] = 0
        self.phi[idx] = -np.linalg.norm(A - self.goal[idx], axis=1)

    def reset_all(self):
        self.reset_idx(np.arange(self.n)); self.m = self._measure(self.Vt, self.fm.sum(-1))

    # ------------------------------------------------------------------ 125 Hz: decoder + position controller
    def _outer(self):
        c = self.c; dt = self.dt_o; nz = c["noise"]; lw = c["lowlevel"]; sc = self.sc; n = self.n
        pLm = self.pL + nz["payload_pos"] * self.rng.standard_normal((n, 3))
        vLm = self.vL + nz["payload_vel"] * self.rng.standard_normal((n, 3))
        p_sp, v_sp, a_sp = self.team.advance(dt, pLm, vLm, pLm[:, 2] < self.zg)
        if self.tap is not None:                              # lets deploy/sim_in_the_loop.py check the ground-station code
            self.tap(dt, pLm, vLm, pLm[:, 2] < self.zg, p_sp, v_sp, a_sp)
        self.kb = (self.kb + 1) % self.K
        self.buf[:, self.kb, :, :3] = p_sp; self.buf[:, self.kb, :, 3:6] = v_sp; self.buf[:, self.kb, :, 6:] = a_sp
        sel = self.buf[np.arange(n), (self.kb - sc["delay"]) % self.K]
        ep = sel[:, :, :3] - self.p; ev = sel[:, :, 3:6] - self.v
        wp = sc["wp"][:, None, None]; zp = sc["zp"][:, None, None]
        self.integ += sc["ki"][:, None, None] * ep * dt
        self.integ[:, :, :2] = np.clip(self.integ[:, :, :2], -lw["int_max_xy"], lw["int_max_xy"])
        self.integ[:, :, 2] = np.clip(self.integ[:, :, 2], -lw["int_max_z"], lw["int_max_z"])
        f = self.mq * (wp ** 2 * ep + 2 * zp * wp * ev + sel[:, :, 6:]) + self.integ
        f[:, :, 2] += self.mq * G
        Tmax = 4 * battery.f_motor_max(self.Vt, c) * sc["cap"]
        self.hr += (Tmax - np.linalg.norm(f, axis=-1) - self.hr) * (dt / c["supervisor"]["tau_hr"])
        self.fcmd, sat = ll.limit_thrust(f, Tmax, self.tilt_max)
        self.sat_time += sat.any(1) * dt
        self.t += dt

    # ------------------------------------------------------------------ 250 Hz: flight control, battery, wind, physics
    def _wind(self, pos, j):
        sc = self.sc; e = self.c["wind"]["edge"]
        sx = 0.5 * (np.tanh((pos[:, 0] - sc["xc"] + sc["hw"]) / e) - np.tanh((pos[:, 0] - sc["xc"] - sc["hw"]) / e))
        sh = sx * 0.5 * (1.0 - np.tanh((pos[:, 2] - sc["ztop"]) / e))
        wv = self.turb[:, j] * sh[:, None]
        wv[:, 1] += sc["W"] * sh
        return wv

    def _inner(self):
        c = self.c; dt = self.dt; sc = self.sc; d = c["drone"]
        w = self.w
        self.wdot += ((w - self.w_prev) / dt - self.wdot) * (dt / (self.gains.acc_tau + dt)); self.w_prev = w.copy()
        fmax = battery.f_motor_max(self.Vt, c) * sc["cap"]
        T, tau = ll.attitude_control(ll.quat_to_R(self.quat), w, self.wdot, self.fcmd, self.gains)
        f4 = self.mix(T, tau, fmax)
        self.nu += (np.sqrt(f4) - self.nu) * (dt / d["tau_motor"])
        self.fm = np.minimum(self.nu ** 2, fmax[:, :, None])
        P = battery.power(self.fm, c)
        I, self.Vt = battery.load(self.soc, P, sc["R0"], c)
        self.soc -= I * dt / (3600.0 * sc["Q"])
        self.Vf += (self.Vt - self.Vf) * (dt / c["battery"]["tau_v"])
        self.energy += P * dt
        if self._windy:
            wind.turb_step(self.turb, (sc["TI"] * sc["W"])[:, None, None], dt, self.rng, c)
        for j in range(2):
            self.xfrc[:, self.b_cf[j], :3] = wind.drag(self.v[:, j] - self._wind(self.p[:, j], j), d["drag"])
        self.xfrc[:, self.b_pl, :3] = wind.drag(self.vL - self._wind(self.pL, 2), c["payload"]["drag"])
        self.sim.step(self.fm.reshape(self.n, 8), self.xfrc)
        self._Vs += self.Vt; self._Ts += self.fm.sum(-1)

    # ------------------------------------------------------------------ measurements, observation
    def _measure(self, V, T):
        nz = self.c["noise"]; n = self.n; r = self.rng.standard_normal
        R = ll.quat_to_R(self.quat)
        pLm = self.pL + nz["payload_pos"] * r((n, 3))
        return dict(p=self.p + nz["pos"] * r((n, 2, 3)), v=self.v + nz["vel"] * r((n, 2, 3)),
                    tilt=R[:, :, :2, 2] + nz["tilt"] * r((n, 2, 2)), thrust=T * self.sc["tb"],
                    vbat=V + nz["vbat"] * r((n, 2)), pL=pLm, vL=self.vL + nz["payload_vel"] * r((n, 3)),
                    grounded=pLm[:, 2] < self.zg, armed=self.armed.copy(), goal=self.goal.copy())

    def obs(self):
        return self.team.observe(self.m)

    def priv(self):
        """Privileged information for the critic (training only): [global 7 | drone 0: 4 | drone 1: 4]."""
        sc = self.sc; o = np.empty((self.n, N_PRIV))
        o[:, 0] = sc["W"] / 5.0; o[:, 1] = sc["xc"]; o[:, 2] = sc["hw"]; o[:, 3] = sc["ztop"] / 2.0
        o[:, 4] = (sc["mL"] - 0.03) / 0.01; o[:, 5] = sc["wp"] / 6.0 - 1.0; o[:, 6] = sc["delay"] / 4.0
        for k in range(2):
            j = 7 + 4 * k
            o[:, j] = self.soc[:, k]; o[:, j + 1] = (sc["R0"][:, k] - 0.13) / 0.05
            o[:, j + 2] = (sc["Q"][:, k] - 0.32) / 0.05; o[:, j + 3] = (sc["cap"][:, k] - 0.97) / 0.03
        return o

    def belief_error(self):
        """Mean absolute error of the belief filter: state of charge, and resistance in ohm."""
        return float(np.abs(self.team.belief.z - self.soc).mean()), float(np.abs(self.team.belief.r - self.sc["R0"]).mean())

    # ------------------------------------------------------------------ policy step
    def step(self, a_raw, auto_reset=True):
        c = self.c; n = self.n; tk = c["task"]; rw = c["reward"]; sv = c["supervisor"]; ar = c["arena"]
        prev_a = self.team.prev.copy()
        self.team.act(np.asarray(a_raw, float), self.m["grounded"])
        self._windy = bool((self.sc["W"] > 0).any())
        self._Vs = np.zeros((n, 2)); self._Ts = np.zeros((n, 2))
        for _ in range(self.pdiv):
            if self.k % self.odiv == 0:
                self._outer()
            self._inner()
            self.k += 1
        self.m = m = self._measure(self._Vs / self.pdiv, self._Ts / self.pdiv)
        self.team.filter(m["vbat"], m["thrust"], self.dt_p, m["grounded"])
        p = self.p; pL = self.pL; vL = self.vL
        grounded = pL[:, 2] < self.zg
        self.gtime = np.where(grounded, self.gtime + self.dt_p, 0.0)
        self.t_air += (~grounded) * self.dt_p
        self.vmin = np.minimum(self.vmin, self.Vf.min(1))
        # ---- task
        phi, dh = self._phi()
        rew = rw["progress"] * (phi - self.phi)
        self.armed |= (pL[:, 2] - self.rad) > tk["arm_height"]
        speed = np.linalg.norm(vL, axis=1)
        at_goal = grounded & self.armed & (dh < tk["goal_tol"]) & (speed < tk["speed_tol"])
        self.dwell = np.where(at_goal, self.dwell + 1, 0)
        delivered = self.dwell >= tk["dwell_steps"]
        rew += delivered * (rw["deliver"] + rw["deliver_acc"] * (1.0 - dh / tk["goal_tol"]))
        touch = grounded & ~self.g_prev
        rew -= touch * rw["impact"] * np.maximum(-self.vz_prev - tk["touchdown_v"], 0.0)
        rew -= rw["drag"] * grounded * np.maximum(np.linalg.norm(vL[:, :2], axis=1) - 0.05, 0.0) * self.dt_p   # no dragging
        rew -= rw["time"] * self.dt_p
        rew -= rw["d_action"] * ((self.team.prev - prev_a) ** 2).sum(1)
        if delivered.any():                                   # next leg: back to where this one started
            i = np.nonzero(delivered)[0]
            self.trips[i] += 1
            g = self.goal[i].copy(); self.goal[i] = self.start[i]; self.start[i] = g
            self.armed[i] = False; self.dwell[i] = 0
            phi[i] = self._phi()[0][i]
        self.phi = phi
        self.g_prev = grounded.copy(); self.vz_prev = vL[:, 2].copy()
        # ---- endings
        lowV = (self.Vf < c["battery"]["v_cut"]).any(1) | (self.soc < c["battery"]["soc_min"]).any(1)
        nohr = (self.hr < sv["hr_min"]).any(1)
        batt = lowV | nohr
        sep = np.linalg.norm(p[:, 0] - p[:, 1], axis=-1)
        out = (np.abs(p[:, :, 0]) > ar["x"]).any(1) | (np.abs(p[:, :, 1]) > ar["y"]).any(1) | (p[:, :, 2] > ar["z"]).any(1) \
            | (np.abs(pL[:, 0]) > ar["x"]) | (np.abs(pL[:, 1]) > ar["y"])
        crash = (p[:, :, 2] < sv["z_min"]).any(1) | (sep < sv["sep_min"]) | out | ~np.isfinite(self.sim.state).all(1)
        settled = grounded & (self.gtime > 0.2)
        fail_air = batt & ~settled & ~crash
        safe_end = batt & settled & ~crash
        stopped = self.team.stop_now & settled & ~crash & ~batt
        timeout = (self.t >= c["sim"]["t_max"]) & ~crash & ~batt & ~stopped
        rew = rew - rw["crash"] * crash - rw["fail_airborne"] * fail_air
        done = crash | batt | stopped | timeout
        self.ret += rew
        info = dict(crash=crash, fail_air=fail_air, safe_end=safe_end, stopped=stopped, timeout=timeout, thrust_limit=nohr & ~crash,
                    trips=self.trips.copy(), t=self.t.copy(), t_air=self.t_air.copy(), vmin=self.vmin.copy(), ret=self.ret.copy(),
                    sat_time=self.sat_time.copy(), soc=self.soc.copy(), energy=self.energy.copy(), delivered=delivered)
        if timeout.any():                                     # a time limit is not a failure: the learner bootstraps from here
            info["term_obs"] = self.obs(); info["term_priv"] = self.priv()
        if auto_reset and done.any():
            self.reset_idx(np.nonzero(done)[0])
            self.m = self._measure(self.Vt, self.fm.sum(-1))
        return self.obs(), rew, done, info


def rollout_delivery(policy, kind="matched", wind_speed=0.0, payload=None, n=16, seed=0, cfg=None, nthread=None,
                     battery_obs="forecast", record=None, max_steps=None):
    """Fly each environment once to the end of its mission. policy(obs, env) -> raw action (n, 7)."""
    c = cfg or params.load_delivery()
    env = DeliveryEnv(n, seed=seed, cfg=c, nthread=nthread, battery_obs=battery_obs,
                      sampler=lambda k, rng: sample_delivery(k, rng, c, kind, wind_speed, payload))
    o = env.obs(); alive = np.ones(n, bool)
    sc0 = {k: v.copy() for k, v in env.sc.items()}
    keys = ("crash", "fail_air", "safe_end", "stopped", "timeout", "thrust_limit")
    res = {k: np.zeros(n, bool) for k in keys}
    res.update(trips=np.zeros(n, int), t=np.zeros(n), t_air=np.zeros(n), vmin=np.zeros(n), ret=np.zeros(n), sat_time=np.zeros(n),
               soc_end=np.zeros((n, 2)), energy=np.zeros((n, 2)))
    trace = []; steps = 0
    while alive.any() and (max_steps is None or steps < max_steps):
        o, r, d, info = env.step(policy(o, env), auto_reset=False)
        steps += 1
        if record is not None and alive[record]:
            i = record; T, sh = env.tensions()
            trace.append([env.t[i], *env.pL[i], *env.p[i].ravel(), *env.Vf[i], *env.soc[i], *env.team.beta[i], env.team.psi[i],
                          sh[i], *env.fm[i].sum(-1), *env.goal[i], env.trips[i], *env.team.belief.z[i], *env.team.belief.r[i], *T[i]])
        fin = d & alive
        if fin.any():
            for k in keys:
                res[k][fin] = info[k][fin]
            for k in ("trips", "t", "t_air", "vmin", "ret", "sat_time"):
                res[k][fin] = info[k][fin]
            res["soc_end"][fin] = info["soc"][fin]; res["energy"][fin] = info["energy"][fin]
            alive &= ~d
        if d.any():
            env.reset_idx(np.nonzero(d)[0], resample=False)
            env.sc["W"][d] = 0.0
            env.m = env._measure(env.Vt, env.fm.sum(-1)); o = env.obs()
    if record is not None:
        res["trace"] = np.array(trace)
        res["trace_cols"] = ["t", "pLx", "pLy", "pLz", "p0x", "p0y", "p0z", "p1x", "p1y", "p1z", "V0", "V1", "soc0", "soc1",
                             "beta0", "beta1", "psi", "share_meas", "thrust0", "thrust1", "goal_x", "goal_y", "trips",
                             "soc_est0", "soc_est1", "r_est0", "r_est1", "tension0", "tension1"]
    res["sc"] = sc0; res["alive"] = alive
    return res
