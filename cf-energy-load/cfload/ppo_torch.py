"""PPO for the delivery task.  Physics runs on CPU threads (MuJoCo); the networks run on the GPU when there is one.

    from cfload.ppo_torch import train
    train("runs/full", battery_obs="forecast", arch="equiv", iters=600)

Every `save_every` updates the run directory gets ckpt.pt (resume with resume=True), and log.csv gets one line per update.
"""
import os, time, json, csv
import numpy as np
import torch
from .capnet import CapNet, Critic
from .delivery import DeliveryEnv
from .scripted import Scripted
from . import params

DEFAULTS = dict(n_envs=2048, horizon=128, iters=600, gamma=0.999, lam=0.95, clip=0.2, epochs=4, minibatches=8,
                lr=3e-4, lr_end=3e-5, ent=0.001, ent_end=0.0, vf=1.0, max_grad=1.0, kl_stop=0.03,
                arch="equiv", battery_obs="forecast", hidden=128, emb=64, log_std0=-1.0,
                warm_start=0, warm_noise=0.1, critic_warmup=20, seed=0, nthread=None, save_every=10, keep_every=100,
                device="auto", resume=False, backend="cpu")
ENDINGS = ("stopped", "safe_end", "fail_air", "crash", "timeout")


class RewardNorm:
    """Divide rewards by the running standard deviation of the discounted return."""

    def __init__(self, n, gamma):
        self.ret = np.zeros(n); self.gamma = gamma; self.mean = 0.0; self.var = 1.0; self.count = 1e-4

    def __call__(self, r, done):
        self.ret = self.ret * self.gamma + r
        m = self.ret.mean(); v = self.ret.var(); n = len(r); tot = self.count + n; d = m - self.mean
        self.var = (self.var * self.count + v * n + d * d * self.count * n / tot) / tot
        self.mean += d * n / tot; self.count = tot
        self.ret[done] = 0.0
        return np.clip(r / np.sqrt(self.var + 1e-8), -10.0, 10.0)

    def state(self):
        return dict(mean=self.mean, var=self.var, count=self.count)


def pick_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def scripted_from_file(path="results/delivery/scripted_tuned.json", key="voltage"):
    """The tuned classical manager if scripts/tune_scripted.py has been run, otherwise the default one."""
    if os.path.exists(path):
        t = json.load(open(path))
        if key in t:
            return Scripted(**t[key]["params"])
    return Scripted(share="voltage", stop_margin=0.12)


def make_env(backend, n, seed=0, nthread=None, battery_obs="forecast", log=print):
    """backend "cpu": MuJoCo on CPU threads.  "mjx": MuJoCo MJX, the whole simulation compiled for the GPU."""
    if backend == "mjx":
        from .mjx_env import MjxDeliveryEnv, on_gpu
        if not on_gpu():
            log("WARNING: JAX sees no GPU - the MJX simulation will run on the CPU and be very slow. Use --backend cpu or fix the JAX install.")
        log(f"building the GPU simulation for {n} environments (the first steps compile, allow a few minutes) ...")
        return MjxDeliveryEnv(n, seed=seed, battery_obs=battery_obs)
    return DeliveryEnv(n, seed=seed, nthread=nthread, battery_obs=battery_obs)


def warm_start(actor, env, dev, steps, noise, log=print, rounds=5, bc_epochs=6, keep=2048):
    """Start the actor as an imitation of the classical manager.
    Round 1: the classical manager flies (with action noise) and labels its own states.
    Later rounds: the network flies and the classical manager labels the states the network reaches (DAgger),
    so the network also learns what to do after its own small errors."""
    pol = scripted_from_file(); rng = np.random.default_rng(123)
    per = max(steps // rounds, 1); Os, As = [], []
    opt = torch.optim.Adam([p for k, p in actor.named_parameters() if not k.startswith("log_std")], lr=1e-3)
    env.reset_all()
    o = env.obs()
    for rd in range(rounds):                                  # missions run on across rounds, so every mission phase is seen
        kp = min(env.n, keep)                                 # all environments fly; the first `keep` are stored
        O = np.empty((per, kp, env.n_obs), np.float32); A = np.empty((per, kp, env.n_act), np.float32)
        trips = 0
        for i in range(per):
            a = pol(o, env)                                   # label
            O[i] = o[:kp]; A[i] = a[:kp]
            if rd == 0:
                act = a + noise * (rng.random((env.n, 1)) < 0.5) * rng.standard_normal(a.shape)
            else:
                with torch.no_grad():
                    act = actor.mean(torch.as_tensor(o, dtype=torch.float32, device=dev)).cpu().numpy()
                act = act + 0.5 * noise * (rng.random((env.n, 1)) < 0.5) * rng.standard_normal(a.shape)
            o, r, d, info = env.step(act)
            trips += int(info["delivered"].sum())
        log(f"warm start round {rd + 1}/{rounds}: {'classical manager' if rd == 0 else 'network'} flying  "
            f"deliveries per minute of flight {trips / (per * env.n * env.dt_p / 60.0):.2f}")
        Os.append(torch.as_tensor(O.reshape(-1, env.n_obs), device=dev)); As.append(torch.as_tensor(A.reshape(-1, env.n_act), device=dev))
        Oa = torch.cat(Os); Aa = torch.cat(As)
        actor.update_norm(Os[-1])                             # input statistics from all warm-start data; frozen afterwards
        N = Oa.shape[0]; bs = min(8192, N)
        for ep in range(bc_epochs):
            perm = torch.randperm(N, device=dev); tot = 0.0; nb = 0
            for j in range(0, N - bs + 1, bs):
                idx = perm[j:j + bs]
                mu = actor.mean(Oa[idx])
                loss = ((torch.tanh(mu) - torch.tanh(Aa[idx])) ** 2).mean() + 1e-3 * (mu ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        log(f"warm start round {rd + 1}/{rounds}: imitation loss {tot / max(nb, 1):.4f}  ({N} samples)")
    env.reset_all()


def train(out, log=print, **kw):
    cfg = {**DEFAULTS, **kw}
    os.makedirs(out, exist_ok=True)
    dev = pick_device(cfg["device"])
    if cfg["nthread"]:                                        # several runs share the machine: keep PyTorch's CPU threads small
        torch.set_num_threads(max(1, min(4, int(cfg["nthread"]) // 2)))
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    env = make_env(cfg["backend"], cfg["n_envs"], cfg["seed"], cfg["nthread"], cfg["battery_obs"], log)
    N, T = cfg["n_envs"], cfg["horizon"]
    actor = CapNet(cfg["arch"], cfg["hidden"], cfg["emb"], cfg["log_std0"]).to(dev)
    critic = Critic(env.n_priv).to(dev)
    opt = torch.optim.Adam([{"params": actor.parameters()}, {"params": critic.parameters()}], lr=cfg["lr"], eps=1e-5)
    rnorm = RewardNorm(N, cfg["gamma"])
    it0 = 0; steps = 0; best = -1e9; ema = None
    ck = os.path.join(out, "ckpt.pt")
    if cfg["resume"] and os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        actor.load_state_dict(s["actor"]); critic.load_state_dict(s["critic"]); opt.load_state_dict(s["opt"])
        rnorm.mean, rnorm.var, rnorm.count = s["rnorm"]["mean"], s["rnorm"]["var"], s["rnorm"]["count"]
        it0 = s["it"]; steps = s["steps"]; best = s.get("best", best); ema = s.get("ema")
        log(f"resumed {ck} at update {it0}")
    else:
        json.dump({k: v for k, v in cfg.items()}, open(os.path.join(out, "config.json"), "w"), indent=1)
        if cfg["warm_start"] > 0:
            warm_start(actor, env, dev, cfg["warm_start"], cfg["warm_noise"], log)
            torch.save(dict(actor=actor.state_dict(), cfg=cfg), os.path.join(out, "warm.pt"))    # the starting point, kept for comparison
        else:                                               # observation statistics from a short run of the initial policy
            o = env.obs(); buf = []
            for _ in range(24):
                with torch.no_grad():
                    a = actor.dist(torch.as_tensor(o, dtype=torch.float32, device=dev)).sample().cpu().numpy()
                buf.append(o); o, *_ = env.step(a)
            actor.update_norm(torch.as_tensor(np.stack(buf), dtype=torch.float32, device=dev))
            env.reset_all()
    f32 = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
    obs = f32(env.obs()); priv = f32(env.priv())
    critic.norm.update(torch.cat([obs, priv], -1))
    B = dict(obs=torch.zeros(T, N, env.n_obs, device=dev), priv=torch.zeros(T, N, env.n_priv, device=dev),
             act=torch.zeros(T, N, env.n_act, device=dev), logp=torch.zeros(T, N, device=dev), val=torch.zeros(T + 1, N, device=dev),
             rew=torch.zeros(T, N, device=dev), done=torch.zeros(T, N, device=dev))
    logf = os.path.join(out, "log.csv"); new_log = not os.path.exists(logf)
    cols = ["update", "steps", "hours", "fps", "del_per_min", "fail_per_min", "rew_per_min", "return", "deliveries", "episode_s"] + list(ENDINGS) + ["kl", "std", "v_loss", "episodes"]
    t_start = time.time()
    for it in range(it0, cfg["iters"]):
        frac = it / max(cfg["iters"] - 1, 1)
        lr = cfg["lr"] + (cfg["lr_end"] - cfg["lr"]) * frac; ent_c = cfg["ent"] + (cfg["ent_end"] - cfg["ent"]) * frac
        for g in opt.param_groups: g["lr"] = lr
        critic_only = cfg["warm_start"] > 0 and it < cfg["critic_warmup"]
        t0 = time.time(); ep = {k: [] for k in ("ret", "trips", "t") + ENDINGS}; n_del = 0; n_fail = 0; r_sum = 0.0
        for t in range(T):
            with torch.no_grad():
                dist = actor.dist(obs); a = dist.sample()
                B["obs"][t] = obs; B["priv"][t] = priv; B["act"][t] = a
                B["logp"][t] = dist.log_prob(a).sum(-1); B["val"][t] = critic(obs, priv)
            o, r, d, info = env.step(a.cpu().numpy())
            rs = rnorm(r, d)
            if "term_obs" in info:                          # time limit: add the value of the state the episode was cut at
                i = np.nonzero(info["timeout"])[0]
                with torch.no_grad():
                    v = critic(f32(info["term_obs"][i]), f32(info["term_priv"][i])).cpu().numpy()
                rs[i] += cfg["gamma"] * v
            B["rew"][t] = f32(rs); B["done"][t] = f32(d)
            n_del += int(info["delivered"].sum()); n_fail += int((info["fail_air"] | info["crash"]).sum()); r_sum += float(r.sum())
            if d.any():
                ep["ret"].append(info["ret"][d]); ep["trips"].append(info["trips"][d]); ep["t"].append(info["t"][d])
                for k in ENDINGS: ep[k].append(info[k][d])
            obs = f32(o); priv = f32(env.priv())
        steps += N * T
        with torch.no_grad():
            B["val"][T] = critic(obs, priv)
            adv = torch.zeros(T, N, device=dev); last = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nd = 1.0 - B["done"][t]
                delta = B["rew"][t] + cfg["gamma"] * B["val"][t + 1] * nd - B["val"][t]
                last = delta + cfg["gamma"] * cfg["lam"] * nd * last; adv[t] = last
            ret = adv + B["val"][:T]
        fo = B["obs"].reshape(T * N, -1); fp = B["priv"].reshape(T * N, -1); fa = B["act"].reshape(T * N, -1)
        fl = B["logp"].reshape(-1); fadv = adv.reshape(-1); fret = ret.reshape(-1)
        fadv = (fadv - fadv.mean()) / (fadv.std() + 1e-8)
        bs = T * N // cfg["minibatches"]; kl = 0.0; vl = 0.0; stop = False
        for e in range(cfg["epochs"]):
            perm = torch.randperm(T * N, device=dev)
            for j in range(cfg["minibatches"]):
                idx = perm[j * bs:(j + 1) * bs]
                dist = actor.dist(fo[idx]); lp = dist.log_prob(fa[idx]).sum(-1)
                ratio = (lp - fl[idx]).exp()
                pg = -torch.min(ratio * fadv[idx], ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * fadv[idx]).mean()
                v_loss = ((critic(fo[idx], fp[idx]) - fret[idx]) ** 2).mean()
                loss = cfg["vf"] * v_loss if critic_only else pg + cfg["vf"] * v_loss - ent_c * dist.entropy().sum(-1).mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), cfg["max_grad"])
                opt.step()
                with torch.no_grad():
                    kl = (fl[idx] - lp).mean().item(); vl = v_loss.item()
                if not critic_only and kl > cfg["kl_stop"]:
                    stop = True; break
            if stop: break
        if cfg["warm_start"] == 0:                            # after a warm start the actor's input scaling stays fixed:
            actor.update_norm(fo)                             # changing it would change a policy that already works
        critic.norm.update(torch.cat([fo, fp], -1))           # statistics for the next update
        cat = lambda k: np.concatenate(ep[k]) if ep[k] else np.zeros(0)
        n_ep = len(cat("ret")); mret = cat("ret").mean() if n_ep else float("nan")
        minutes = N * T * env.dt_p / 60.0                     # simulated flight time in this update
        row = dict(del_per_min=n_del / minutes, fail_per_min=n_fail / minutes, rew_per_min=r_sum / minutes, update=it + 1, steps=steps, hours=(time.time() - t_start) / 3600, fps=N * T / (time.time() - t0), episodes=n_ep,
                   deliveries=cat("trips").mean() if n_ep else float("nan"), episode_s=cat("t").mean() if n_ep else float("nan"),
                   kl=kl, std=actor.log_std().exp().mean().item(), v_loss=vl, **{"return": mret},
                   **{k: (cat(k).mean() if n_ep else float("nan")) for k in ENDINGS})
        with open(logf, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            if new_log: w.writeheader(); new_log = False
            w.writerow({k: (f"{row[k]:.4g}" if isinstance(row[k], float) else row[k]) for k in cols})
        log(f"update {it + 1:4d}/{cfg['iters']}  {steps / 1e6:7.2f}M steps  {row['fps']:6.0f}/s | per minute of flight: reward {row['rew_per_min']:6.1f}  "
            f"deliveries {row['del_per_min']:5.2f}  failures {row['fail_per_min']:5.2f} | finished episodes: {n_ep:4d}  return {mret:7.1f}  "
            f"stopped {row['stopped']:.2f} | kl {kl:.3f} std {row['std']:.2f}{'  (critic only)' if critic_only else ''}")
        ema = row["rew_per_min"] if ema is None else 0.9 * ema + 0.1 * row["rew_per_min"]
        state = dict(actor=actor.state_dict(), critic=critic.state_dict(), opt=opt.state_dict(), rnorm=rnorm.state(), it=it + 1, steps=steps,
                     cfg=cfg, best=best, ema=ema)
        if (it + 1) % cfg["save_every"] == 0 or it + 1 == cfg["iters"]:
            torch.save(state, ck + ".tmp"); os.replace(ck + ".tmp", ck)
            if ema is not None and ema > best and not critic_only:
                best = ema; state["best"] = best; torch.save(state, os.path.join(out, "best.pt"))
        if (it + 1) % cfg["keep_every"] == 0:
            torch.save(state, os.path.join(out, f"ckpt_{it + 1:05d}.pt"))
    return actor, critic


def load_actor(path, device="cpu"):
    s = torch.load(path, map_location=device, weights_only=False); c = s["cfg"]
    actor = CapNet(c["arch"], c["hidden"], c["emb"], c["log_std0"]).to(device)
    actor.load_state_dict(s["actor"]); actor.eval()
    return actor, c


def export_numpy(ckpt, out):
    """Write the actor of a checkpoint as a .npz file that cfload.capnet.NumpyPolicy can fly without PyTorch."""
    actor, c = load_actor(ckpt)
    w = actor.export(); w["battery_obs"] = c["battery_obs"]
    np.savez(out, **w)
    return actor, c
