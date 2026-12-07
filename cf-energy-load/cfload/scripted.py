"""Classical managers for the delivery task. They act through the same action interface as the learned policy
(cfload.team.Team) and use only measurements that exist on hardware, so they are both the non-learning baseline
and a check that the task can be done at all.

    lift -> cruise to the goal with a braking profile -> descend -> release -> next leg
    load share: equal, or shifted toward the drone with the higher loaded voltage
    speed: fixed, or scaled down as the forecast thrust margin shrinks (m_ref > 0)
    stop: "forecast" - when the belief filter predicts less than `stop_margin` thrust margin 10 s into the next leg
          "voltage"  - when the filtered voltage seen while carrying has fallen below `v_stop`
"""
import numpy as np
from .team import static_share


class Scripted:
    def __init__(self, share="voltage", K=1.0, v_cruise=1.0, h_cruise=0.30, a_dec=0.7, v_up=0.4, v_down=0.3,
                 beta_lo_deg=20.0, stop_margin=0.12, stop="forecast", v_stop=3.25, k_near=1.2, k_trim=0.6, m_ref=0.0):
        self.share = share; self.K = K; self.v = v_cruise; self.h = h_cruise; self.a_dec = a_dec
        self.v_up = v_up; self.v_down = v_down; self.b_lo = np.deg2rad(beta_lo_deg)
        self.stop_margin = stop_margin; self.stop = stop; self.v_stop = v_stop; self.k_near = k_near; self.k_trim = k_trim; self.m_ref = m_ref
        self.phase = None

    def __call__(self, obs, env):
        tm = env.team; m = env.m; n = env.n; rad = env.c["payload"]["radius"]
        if self.phase is None or len(self.phase) != n:
            self.phase = np.zeros(n, int); self.goal = m["goal"].copy(); self.v_carry = np.full((n, 2), 4.2)
        new_leg = np.linalg.norm(m["goal"] - self.goal, axis=1) > 1e-6          # delivered (or reset): start over
        fresh = (env.t < 0.05)
        self.phase[new_leg | fresh] = 0; self.goal = m["goal"].copy()
        self.v_carry[fresh] = 4.2
        air = ~m["grounded"]                                                    # lowest filtered voltage seen while carrying
        self.v_carry[air] = np.minimum(self.v_carry[air], tm.Vf[air])
        pL, vL, g = m["pL"], m["vL"], m["grounded"]
        e = m["goal"] - pL[:, :2]; d = np.linalg.norm(e, axis=1) + 1e-9          # measured payload to goal
        ea = m["goal"] - tm.r[:, :2]; da = np.linalg.norm(ea, axis=1) + 1e-9     # commanded payload point to goal
        h = pL[:, 2] - rad
        sp = np.linalg.norm(vL, axis=1)
        ph = self.phase
        ph[(ph == 0) & (h > self.h - 0.04)] = 1
        ph[(ph == 1) & (d < 0.06) & (da < 0.06) & (sp < 0.20)] = 2
        ph[(ph == 2) & ~g & (d > 0.12)] = 1                                     # drifted off while descending: approach again
        ph[(ph == 2) & g & (d > 0.09)] = 0                                      # set down off target: lift again
        v = np.zeros((n, 3))
        lift = ph == 0; cruise = ph == 1; down = ph == 2
        # fly more gently when the forecast thrust margin is thin (m_ref = 0 switches this off)
        gentle = np.clip(tm.fc[:, :, 0].min(1) / self.m_ref, 0.35, 1.0) if self.m_ref > 0 else np.ones(n)
        v[lift, 2] = (self.v_up * gentle)[lift]
        spd = np.minimum(np.minimum(self.v * gentle, np.sqrt(2 * self.a_dec * gentle * da)), self.k_near * da)
        v[cruise, :2] = (ea / da[:, None] * spd[:, None] + self.k_trim * np.where((da < 0.10)[:, None], e, 0.0))[cruise]
        v[cruise, 2] = np.clip(2.0 * (self.h - h), -0.3, 0.3)[cruise]
        v[down, :2] = np.clip(1.0 * e, -0.10, 0.10)[down]
        v[down, 2] = np.where(h > 0.06, -self.v_down, -0.12)[down]
        # ---- load share -> cable angles (the more loaded drone flies at the smaller angle)
        if self.share == "voltage":
            s = np.clip(0.5 + self.K * (tm.Vf[:, 0] - tm.Vf[:, 1]), 0.25, 0.75)
        else:
            s = np.full(n, 0.5)
        hi = np.maximum(s, 1 - s)
        b_other = np.arctan(np.tan(self.b_lo) * hi / (1 - hi))
        beta = np.where((s >= 0.5)[:, None], np.stack([np.full(n, self.b_lo), b_other], 1), np.stack([b_other, np.full(n, self.b_lo)], 1))
        beta = np.clip(beta, tm.bmin, tm.bmax)
        # ---- stop: before lifting, check that both drones can still carry for the next leg
        if self.stop == "forecast":
            weak = tm.fc[:, :, 0].min(1) < self.stop_margin
        else:
            weak = self.v_carry.min(1) < self.v_stop
        stop = g & (ph == 0) & (h < 0.02) & weak & (env.t > 1.0)
        v[stop] = 0.0
        return tm.encode(v, np.zeros(n), beta, stop)
