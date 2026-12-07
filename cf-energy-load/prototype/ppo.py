"""Minimal PPO (numpy only, manual backprop) for the 5 Hz load manager.

mode = "scratch"  : policy outputs share and speed directly
mode = "residual" : policy outputs corrections on top of the voltage-balance rule
"""
import numpy as np, time, pickle, sys, json
from sim import Sim, sample_scenarios


class MLP:
    def __init__(self, sizes, rng, out_gain=0.01):
        self.W, self.b = [], []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            g = np.sqrt(2) if i < len(sizes) - 2 else out_gain
            M = rng.standard_normal((max(a, b), min(a, b)))
            q, _ = np.linalg.qr(M)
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
    def __init__(self, params, lr):
        self.p = params; self.lr = lr; self.t = 0
        self.m = [np.zeros_like(x) for x in params]; self.v = [np.zeros_like(x) for x in params]

    def step(self, grads, max_norm=0.5):
        gn = np.sqrt(sum((g ** 2).sum() for g in grads))
        sc = min(1.0, max_norm / (gn + 1e-8))
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            g = g * sc
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


_CURV = {}
def act_map(a, o, mode, base):
    if mode == "residual_curv":          # corrections on top of the classical voltage + path-speed rule
        if "pol" not in _CURV:
            from managers import volt_curv_rule
            _CURV["pol"] = volt_curv_rule(**base)
        class _S: n = len(o)
        s_b, v_b = _CURV["pol"](o, _S)
        return np.clip(s_b, 0.2, 0.8) + 0.2 * np.tanh(a[:, 0]), v_b * (1 + 0.3 * np.tanh(a[:, 1]))
    if mode == "scratch":
        return 0.5 + 0.3 * np.tanh(a[:, 0]), 0.95 + 0.65 * np.tanh(a[:, 1])
    s_b = np.clip(0.5 + base["K"] * (o[:, 0] - o[:, 1]), 0.2, 0.8)
    return s_b + 0.2 * np.tanh(a[:, 0]), base["v0"] + 0.4 * np.tanh(a[:, 1])


def load_policy(path):
    d = pickle.load(open(path, "rb"))
    actor = MLP([1, 1], np.random.default_rng(0)); actor.W, actor.b = d["W"], d["b"]
    def pol(o, sim):
        mu = actor.forward(np.clip((o - d["mean"]) / d["std"], -8, 8))
        return act_map(mu, o, d["mode"], d["base"])
    return pol


def train(mode="scratch", iters=250, N=256, T=128, seed=0, out="policy.pkl", base=None, log=print,
          gamma=0.999, lam=0.95, clip=0.2, epochs=5, mb=4096, lr0=3e-4, rscale=0.05, ent=0.0):
    rng = np.random.default_rng(seed)
    sim = Sim(N, seed=seed + 100)
    nO, nA = sim.n_obs, sim.n_act
    actor = MLP([nO, 64, 64, nA], rng, 0.01); critic = MLP([nO, 64, 64, 1], rng, 1.0)
    logstd = np.full(nA, -0.7)
    opt_a = Adam(actor.params() + [logstd], lr0); opt_c = Adam(critic.params(), lr0)
    # observation statistics from a short random-action warm-up
    o = sim.obs(); buf = []
    for _ in range(40):
        s, v = act_map(rng.standard_normal((N, nA)), o, mode, base)
        o, _, _, _ = sim.step(s, v); buf.append(o)
    buf = np.concatenate(buf); mean = buf.mean(0); var = buf.var(0) + 1e-4; cnt = len(buf)
    ep_ret = np.zeros(N); hist = []; fin_ret = []; fin_dist = []; fin_crash = []
    t0 = time.time()
    for it in range(iters):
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
            s, v = act_map(a, o, mode, base)
            o, r, d, info = sim.step(s, v)
            Rw[t] = r * rscale; D[t] = d; ep_ret += r
            if d.any():
                fin_ret += list(ep_ret[d]); fin_dist += list(info["dist"][d]); fin_crash += list(info["crash"][d])
                ep_ret[d] = 0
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
            for i in range(0, B, mb):
                j = perm[i:i + mb]; n = len(j)
                mu = actor.forward(Of[j]); sd = np.exp(logstd)
                zz = (Af[j] - mu) / sd
                lp = (-0.5 * zz ** 2 - logstd).sum(1)
                ratio = np.exp(np.clip(lp - LPf[j], -20, 20))
                a_ = advf[j]
                active = ~(((ratio > 1 + clip) & (a_ > 0)) | ((ratio < 1 - clip) & (a_ < 0)))
                g = -(ratio * a_ * active) / n                       # dLoss/dlogp
                dmu = g[:, None] * zz / sd
                dls = (g[:, None] * (zz ** 2 - 1)).sum(0) - ent
                opt_a.step(actor.backward(dmu) + [dls])
                vp = critic.forward(Of[j])[:, 0]
                opt_c.step(critic.backward(((vp - retf[j]) / n)[:, None]))
        # update observation statistics
        bo = Oraw.reshape(-1, nO); m2 = bo.mean(0); v2 = bo.var(0); k = len(bo)
        tot = cnt + k
        var = (cnt * var + k * v2 + (mean - m2) ** 2 * cnt * k / tot) / tot
        mean = (cnt * mean + k * m2) / tot; cnt = min(tot, 2_000_000)
        if (it + 1) % 10 == 0 or it == iters - 1:
            nr = max(len(fin_ret), 1)
            rec = dict(it=it + 1, steps=(it + 1) * T * N, ret=float(np.mean(fin_ret[-800:])) if fin_ret else 0.0,
                       dist=float(np.mean(fin_dist[-800:])) if fin_dist else 0.0,
                       crash=float(np.mean(fin_crash[-800:])) if fin_crash else 0.0,
                       std=np.exp(logstd).round(3).tolist(), sec=round(time.time() - t0))
            hist.append(rec); log(json.dumps(rec))
            pickle.dump(dict(W=actor.W, b=actor.b, mean=mean, std=np.sqrt(var), mode=mode, base=base, hist=hist),
                        open(out, "wb"))
    return hist


if __name__ == "__main__":
    mode = sys.argv[1]; iters = int(sys.argv[2]); out = sys.argv[3]; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    base = None
    if mode == "residual":
        base = dict(K=1.0, v0=0.9)      # tuned voltage-balance rule (see tune.log)
    if mode == "residual_curv":
        from evaluate_common import CURV; base = dict(CURV)
    train(mode, iters, out=out, seed=seed, base=base, log=lambda s: print(s, flush=True))
