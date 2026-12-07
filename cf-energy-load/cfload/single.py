"""One drone (no cables) with the same battery model and flight controller as the pair.
Used for the phase-1 checks: hover power, endurance, step response, path tracking."""
import numpy as np
from . import params, model, battery, lowlevel as ll
from .batchsim import BatchSim

G = ll.G


class SingleDrone:
    def __init__(self, n=1, cfg=None, soc0=1.0, r0=None, capacity=None, nthread=None):
        self.c = c = cfg or params.load()
        self.n = n
        self.sim = BatchSim(model.single_xml(c), n, nthread=nthread)
        self.m = params.drone_mass(c)
        self.g = ll.Gains(c); self.mix = ll.Mixer(c)
        self.dt = c["sim"]["dt"]; self.div = c["sim"]["outer_div"]
        self.r0 = np.full(n, r0 if r0 is not None else c["battery"]["r0"])
        self.Q = np.full(n, capacity if capacity is not None else c["battery"]["capacity_ah"])
        self.soc = np.full(n, float(soc0))
        f0 = self.m * G / 4
        self.nu = np.full((n, 4), np.sqrt(f0)); self.fm = self.nu ** 2
        P = battery.power(self.fm, c)
        _, self.V = battery.load(self.soc, P, self.r0, c)
        self.Vf = self.V.copy()
        self.integ = np.zeros((n, 3)); self.fcmd = np.tile(np.array([0, 0, self.m * G]), (n, 1))
        self.w_prev = np.zeros((n, 3)); self.wdot = np.zeros((n, 3))
        self.k = 0; self.t = 0.0; self.P = P; self.I = np.zeros(n); self.sat = np.zeros(n, bool)

    @property
    def p(self): return self.sim.qpos[:, 0:3]
    @property
    def v(self): return self.sim.qvel[:, 0:3]

    def step(self, p_ref, v_ref=0.0, a_ref=0.0):
        c = self.c; k = c["control"]; dt = self.dt
        q = self.sim.qpos[:, 3:7]; w = self.sim.qvel[:, 3:6]
        fmax = battery.f_motor_max(self.V, c)
        if self.k % self.div == 0:
            dto = dt * self.div
            ep = p_ref - self.p; ev = v_ref - self.v
            self.integ = np.clip(self.integ + k["ki"] * self.m * ep * dto * k["w_pos"] ** 2 * 0.15, -k["int_max"], k["int_max"])
            f = self.m * (a_ref + G * ll.E3) + self.m * (k["w_pos"] ** 2 * ep + 2 * k["z_pos"] * k["w_pos"] * ev) + self.integ
            self.fcmd, self.sat = ll.limit_thrust(f, 4 * fmax, np.deg2rad(c["drone"]["tilt_max_deg"]))
        self.wdot += ((w - self.w_prev) / dt - self.wdot) * (dt / (self.g.acc_tau + dt)); self.w_prev = w.copy()
        T, tau = ll.attitude_control(ll.quat_to_R(q), w, self.wdot, self.fcmd, self.g)
        f4 = self.mix(T, tau, fmax)
        self.nu += (np.sqrt(f4) - self.nu) * (dt / c["drone"]["tau_motor"])
        self.fm = np.minimum(self.nu ** 2, fmax[:, None])
        self.P = battery.power(self.fm, c)
        self.I, self.V = battery.load(self.soc, self.P, self.r0, c)
        self.soc = self.soc - self.I * dt / (3600.0 * self.Q)
        self.Vf += (self.V - self.Vf) * (dt / c["battery"]["tau_v"])
        self.sim.step(self.fm)
        self.k += 1; self.t += dt
