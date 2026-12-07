"""Minimal PPO (NumPy only, manual backprop) for the 10 Hz load manager.

Policy modes
  scratch        : share = 0.5 + 0.3 tanh(a0),               speed = 0.75 + 0.45 tanh(a1)
  residual_volt  : share = voltage rule + 0.2 tanh(a0),      speed = v0 + 0.3 tanh(a1)
  residual_curv  : share = voltage rule + 0.2 tanh(a0),      speed = path-speed rule * (1 + 0.3 tanh(a1))
The network is tiny (2 x 64 tanh), so this runs on the CPU; the cost is the simulation.
"""
import json, os, pickle, time
import numpy as np
from . import params, managers
from .env import PairEnv


class MLP:
    def __init__(self, sizes, rng, out_gain=0.01):
        self.W, self.b = [], []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            g = np.sqrt(2) if i < len(sizes) - 2 else out_gain
            q, _ = np.linalg.qr(rng.standard_normal((max(a, b), min(a, b))))
            q = q if a >= b else q.T
            self.W.append(g * q); self.b.append(np.zeros(b))

    def forward(self, x):
        self.h = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
            self.h.append(x)
        return x

    def backward(self, d):
        L = len(self.W); gW = [None] * L; gb = [None] * L
        for i in reversed(range(L)):
            if i < L - 1:
                d = d * (1 - self.h[i + 1] ** 2)
            gW[i] = self.h[i].T @ d; gb[i] = d.sum(0)
            d = d @ self.W[i].T
        return gW + gb

    def params(self):
        return self.W + self.b


class Adam:
    def __init__(self, params_, lr):
        self.p = params_; self.lr = lr; self.t = 0
        self.m = [np.zeros_like(x) for x in params_]; self.v = [np.zeros_like(x) for x in params_]

    def step(self, grads, max_norm=0.5):
        gn = np.sqrt(sum((g ** 2).sum() for g in grads))
        sc = min(1.0, max_norm / (gn + 1e-8))
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            g = g * sc
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


class ActionMap:
    """Turns raw network outputs into (share target, speed target) for one policy mode."""

    def __init__(self, mode, cfg, base=None):
        self.mode = mode; self.base = dict(base or {})
        if mode == "residual_volt":
            self.rule = managers.volt_rule(**self.base)
        elif mode == "residual_curv":
            self.rule = managers.volt_curv_rule(cfg, **self.base)
        elif mode != "scratch":
            raise ValueError(mode)

    def __call__(self, a, o):
        if self.mode == "scratch":
            return 0.5 + 0.3 * np.tanh(a[:, 0]), 0.75 + 0.45 * np.tanh(a[:, 1])
        s_b, v_b = self.rule(o, None)
        s = np.clip(s_b, 0.2, 0.8) + 0.2 * np.tanh(a[:, 0])
        if self.mode == "residual_volt":
            return s, v_b + 0.3 * np.tanh(a[:, 1])
        return s, v_b * (1 + 0.3 * np.tanh(a[:, 1]))


def load_policy(path, cfg):
    """Deterministic (mean-action) manager from a saved policy file."""
    d = pickle.load(open(path, "rb"))
    actor = MLP([1, 1], np.random.default_rng(0)); actor.W, actor.b = d["W"], d["b"]
    amap = ActionMap(d["mode"], cfg, d["base"])
    def pol(o, env):
        return amap(actor.forward(np.clip((o - d["mean"]) / d["std"], -8, 8)), o)
    return pol


def train(mode="residual_curv", steps=10_000_000, n_envs=256, horizon=128, seed=0, out="results/policies/policy.pkl",
          base=None, cfg=None, nthread=None, log=print, resume=True,
          gamma=0.9995, lam=0.95, clip=0.2, epochs=5, minibatch=4096, lr0=3e-4, rscale=0.1, save_every=5):
    cfg = cfg or params.load()
    N, T = n_envs, horizon
    iters = max(1, int(np.ceil(steps / (N * T))))
    rng = np.random.default_rng(seed)
    env = PairEnv(N, seed=seed + 100, cfg=cfg, nthread=nthread)
    nO, nA = env.n_obs, env.n_act
    amap = ActionMap(mode, cfg, base)
    actor = MLP([nO, 64, 64, nA], rng, 0.01); critic = MLP([nO, 64, 64, 1], rng, 1.0)
    logstd = np.full(nA, -0.7)
    it0 = 0; hist = []
    ck = out + ".ckpt"
    if resume and os.path.exists(ck):
        d = pickle.load(open(ck, "rb"))
        if d["mode"] == mode and d["iters"] == iters:
            actor.W, actor.b, critic.W, critic.b = d["W"], d["b"], d["cW"], d["cb"]
            logstd = d["logstd"]; it0 = d["it"]; hist = d["hist"]
            log(f"resuming {out} from iteration {it0}/{iters}")
    opt_a = Adam(actor.params() + [logstd], lr0); opt_c = Adam(critic.params(), lr0)
    o = env.obs()
    if it0 > 0:
        mean, var, cnt = d["mean"], d["std"] ** 2, d["cnt"]
    else:                                   # observation statistics from a short random-action warm-up
        buf = []
        for _ in range(20):
            s, v = amap(rng.standard_normal((N, nA)), o)
            o, _, _, _ = env.step(s, v); buf.append(o)
        buf = np.concatenate(buf); mean = buf.mean(0); var = buf.var(0) + 1e-4; cnt = len(buf)
    ep_ret = np.zeros(N); fin_ret = []; fin_dist = []; fin_crash = []
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for it in range(it0, iters):
        std_o = np.sqrt(var)
        O = np.empty((T, N, nO)); A = np.empty((T, N, nA)); LP = np.empty((T, N)); V = np.empty((T + 1, N))
        Rw = np.empty((T, N)); D = np.empty((T, N)); Oraw = np.empty((T, N, nO))
        sd = np.exp(logstd)
        for t in range(T):
            on = np.clip((o - mean) / std_o, -8, 8)
            mu = actor.forward(on); a = mu + sd * rng.standard_normal((N, nA))
            O[t] = on; Oraw[t] = o; A[t] = a
            LP[t] = (-0.5 * ((a - mu) / sd) ** 2 - logstd).sum(1)
            V[t] = critic.forward(on)[:, 0]
            s, v = amap(a, o)
            o, r, dn, info = env.step(s, v)
            # a time-limit ending is a truncation: keep bootstrapping there
            term = dn & ~info["timeout"]
            Rw[t] = r * rscale; D[t] = term; ep_ret += r
            if dn.any():
                fin_ret += list(ep_ret[dn]); fin_dist += list(info["dist"][dn]); fin_crash += list(info["crash"][dn])
                ep_ret[dn] = 0
        V[T] = critic.forward(np.clip((o - mean) / std_o, -8, 8))[:, 0]
        adv = np.empty((T, N)); last = 0
        for t in reversed(range(T)):
            delta = Rw[t] + gamma * V[t + 1] * (1 - D[t]) - V[t]
            last = delta + gamma * lam * (1 - D[t]) * last
            adv[t] = last
        ret = adv + V[:T]
        Of = O.reshape(-1, nO); Af = A.reshape(-1, nA); LPf = LP.ravel(); advf = adv.ravel(); retf = ret.ravel()
        advf = (advf - advf.mean()) / (advf.std() + 1e-8)
        lr = lr0 * (1 - it / iters); opt_a.lr = lr; opt_c.lr = lr
        B = len(Of)
        for _ in range(epochs):
            perm = rng.permutation(B)
            for i in range(0, B, minibatch):
                j = perm[i:i + minibatch]; n = len(j)
                mu = actor.forward(Of[j]); sd = np.exp(logstd)
                zz = (Af[j] - mu) / sd
                lp = (-0.5 * zz ** 2 - logstd).sum(1)
                ratio = np.exp(np.clip(lp - LPf[j], -20, 20))
                a_ = advf[j]
                active = ~(((ratio > 1 + clip) & (a_ > 0)) | ((ratio < 1 - clip) & (a_ < 0)))
                g = -(ratio * a_ * active) / n
                dmu = g[:, None] * zz / sd
                dls = (g[:, None] * (zz ** 2 - 1)).sum(0)
                opt_a.step(actor.backward(dmu) + [dls])
                vp = critic.forward(Of[j])[:, 0]
                opt_c.step(critic.backward(((vp - retf[j]) / n)[:, None]))
        bo = Oraw.reshape(-1, nO); m2 = bo.mean(0); v2 = bo.var(0); k = len(bo)
        tot = cnt + k
        var = (cnt * var + k * v2 + (mean - m2) ** 2 * cnt * k / tot) / tot
        mean = (cnt * mean + k * m2) / tot; cnt = min(tot, 2_000_000)
        last_it = it == iters - 1
        if (it + 1) % save_every == 0 or last_it:
            rec = dict(it=it + 1, iters=iters, steps=(it + 1) * T * N,
                       ret=float(np.mean(fin_ret[-800:])) if fin_ret else 0.0,
                       dist=float(np.mean(fin_dist[-800:])) if fin_dist else 0.0,
                       crash=float(np.mean(fin_crash[-800:])) if fin_crash else 0.0,
                       std=np.exp(logstd).round(3).tolist(), sec=round(time.time() - t0))
            hist.append(rec); log(json.dumps(rec))
            common = dict(W=actor.W, b=actor.b, mean=mean, std=np.sqrt(var), mode=mode, base=amap.base, hist=hist)
            pickle.dump(common, open(out, "wb"))
            pickle.dump(dict(common, cW=critic.W, cb=critic.b, logstd=logstd, it=it + 1, iters=iters, cnt=cnt), open(ck, "wb"))
    return hist
