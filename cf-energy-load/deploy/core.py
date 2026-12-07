"""Ground-station core: everything that runs on the PC next to the motion-capture system.

It contains no simulator code.  It wraps the two pieces that training used unchanged:
    cfload.team.Team          battery belief filter, thrust forecast, observation, action decoder
    cfload.capnet.NumpyPolicy the trained network as plain NumPy

Call order (the simulator calls the same two functions in the same order):
    every 80 ms   policy_tick(meas)            measurements in, decision made
    every 8-10 ms setpoint_tick(dt, pL, vL, grounded)   position / velocity / acceleration set-point for each drone out
"""
import numpy as np
from cfload import params
from cfload.team import Team
from cfload.capnet import NumpyPolicy


class GroundStationCore:
    def __init__(self, policy_path, cfg=None):
        self.cfg = cfg or params.load_delivery()
        self.policy = NumpyPolicy(policy_path)
        self.team = Team(1, self.cfg, self.policy.battery_obs)
        self.dt_policy = self.cfg["sim"]["dt"] * self.cfg["sim"]["policy_div"]

    def reset(self, p, pL, vbat):
        """p (2,3) drone positions, pL (3,) payload position, vbat (2,) pack voltages, all in the pit frame."""
        self.team.reset(np.array([0]), np.asarray(p, float)[None], np.asarray(pL, float)[None], np.asarray(vbat, float)[None])
        self._first = True

    def policy_tick(self, meas):
        """meas: dict with  p, v (2,3); tilt (2,2) = x,y of each drone's thrust axis; thrust (2,) N; vbat (2,) V;
        pL, vL (3,); grounded, armed (bool); goal (2,).  Returns the raw action and a few numbers worth logging."""
        m = {k: np.asarray(v)[None] for k, v in meas.items()}
        if not self._first:                                   # the reset already used the first voltage reading
            self.team.filter(m["vbat"], m["thrust"], self.dt_policy, m["grounded"])
        self._first = False
        obs = self.team.observe(m)
        a = self.policy(obs)
        self.team.act(a, m["grounded"])
        tm = self.team
        return a[0], dict(stop=bool(tm.stop_now[0]), soc_est=tm.belief.z[0].copy(), r_est=tm.belief.r[0].copy(),
                          cable_angle_deg=np.rad2deg(tm.beta[0]), margin_10s=tm.fc[0, :, 0].copy())

    def setpoint_tick(self, dt, pL, vL, grounded):
        """pL, vL: payload position / velocity.  Returns position, velocity, acceleration set-points, (2,3) each."""
        p, v, a = self.team.advance(dt, np.asarray(pL, float)[None], np.asarray(vL, float)[None], np.array([bool(grounded)]))
        return p[0], v[0], a[0]
