"""CAP-Net: the policy network for the delivery task (PyTorch for training, NumPy for the ground station).

Observation = [global (27) | drone 0 token (41) | drone 1 token (41)]   (built by cfload.team.Team.observe)
Action      = [payload velocity (3), heading rate, stop | cable angle drone 0, cable angle drone 1]

arch "equiv":  one shared encoder reads each drone's token (motion, thrust, battery belief, thrust-envelope forecast);
               each drone's embedding is combined with its partner's and with the task embedding by one shared network.
               A per-drone head gives that drone's cable angle; a team head that sees the sum of both gives the five
               team actions.  Swapping the two drones in the input swaps the two cable angles and changes nothing else,
               by construction - what is learned about a weak pack on drone 0 holds for drone 1 without being relearned.
arch "mlp":    one plain network on the whole observation (ablation).

The critic is used in training only and also receives quantities no sensor provides (true charge, resistance,
capacity, wind, payload mass).
"""
import numpy as np
import torch
import torch.nn as nn
from .team import N_OBS, N_GLOB, N_TOK, N_ACT

N_TEAM = 5


class RunningNorm(nn.Module):
    def __init__(self, dim, clip=8.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim)); self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4)); self.clip = clip

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1]).to(self.mean.dtype)
        n = x.shape[0]; m = x.mean(0); v = x.var(0, unbiased=False)
        tot = self.count + n; d = m - self.mean
        self.var.copy_((self.var * self.count + v * n + d * d * self.count * n / tot) / tot)
        self.mean.copy_(self.mean + d * n / tot); self.count.copy_(tot)

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-4)).clamp(-self.clip, self.clip)


def mlp(sizes, out_gain=1.0):
    layers = []
    for i in range(len(sizes) - 1):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        last = i == len(sizes) - 2
        nn.init.orthogonal_(lin.weight, gain=out_gain if last else 2 ** 0.5); nn.init.zeros_(lin.bias)
        layers.append(lin)
        if not last:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class CapNet(nn.Module):
    def __init__(self, arch="equiv", hidden=128, emb=64, log_std0=-1.0, stop_bias=-0.42, stop_log_std=-1.05):
        super().__init__()
        assert arch in ("equiv", "mlp")
        self.arch = arch; self.hidden = hidden; self.emb = emb
        self.norm_g = RunningNorm(N_GLOB); self.norm_t = RunningNorm(N_TOK)
        if arch == "equiv":
            self.enc_t = mlp([N_TOK, hidden, emb]); self.enc_g = mlp([N_GLOB, hidden, emb])
            self.mix = mlp([3 * emb, hidden, emb])
            self.head_d = mlp([emb, 1], out_gain=0.01)
            self.head_t = mlp([2 * emb, hidden, N_TEAM], out_gain=0.01)
            last = self.head_t[-1]
        else:
            self.body = mlp([N_OBS, 2 * hidden, 2 * hidden, N_ACT], out_gain=0.01)
            last = self.body[-1]
        with torch.no_grad():
            last.bias[4] = stop_bias                           # start out not asking to stop
        self.log_std_team = nn.Parameter(torch.full((N_TEAM,), float(log_std0)))
        with torch.no_grad():
            self.log_std_team[4] = stop_log_std                # the stop output keeps enough noise to be tried now and then
        self.log_std_beta = nn.Parameter(torch.full((1,), float(log_std0)))   # one value for both drones

    def split(self, obs):
        return obs[..., :N_GLOB], obs[..., N_GLOB:].reshape(*obs.shape[:-1], 2, N_TOK)

    @torch.no_grad()
    def update_norm(self, obs):
        g, t = self.split(obs)
        self.norm_g.update(g); self.norm_t.update(t)           # token statistics pooled over both drones

    def mean(self, obs):
        g, t = self.split(obs)
        g = self.norm_g(g); t = self.norm_t(t)
        if self.arch == "mlp":
            return self.body(torch.cat([g, t.flatten(-2)], -1))
        eg = self.enc_g(g); et = self.enc_t(t)
        h = self.mix(torch.cat([et, et.flip(-2), eg.unsqueeze(-2).expand(*et.shape[:-1], eg.shape[-1])], -1))
        beta = self.head_d(h).squeeze(-1)
        team = self.head_t(torch.cat([h.sum(-2), eg], -1))
        return torch.cat([team, beta], -1)

    def log_std(self):
        return torch.cat([self.log_std_team, self.log_std_beta.expand(2)]).clamp(-3.0, 0.3)

    def dist(self, obs):
        return torch.distributions.Normal(self.mean(obs), self.log_std().exp())

    def export(self):
        """Weights for the NumPy policy on the ground station."""
        out = {"arch": self.arch}
        for k, v in self.state_dict().items():
            out[k.replace(".", "__")] = v.detach().cpu().numpy().astype(np.float64)
        return out


class Critic(nn.Module):
    def __init__(self, n_priv, hidden=256):
        super().__init__()
        self.norm = RunningNorm(N_OBS + n_priv)
        self.net = mlp([N_OBS + n_priv, hidden, hidden, 1])

    def forward(self, obs, priv):
        return self.net(self.norm(torch.cat([obs, priv], -1))).squeeze(-1)


def swap_drones(obs):
    """The same situation with the two drones' labels exchanged (works for torch tensors and NumPy arrays)."""
    g = obs[..., :N_GLOB]; t0 = obs[..., N_GLOB:N_GLOB + N_TOK]; t1 = obs[..., N_GLOB + N_TOK:]
    return torch.cat([g, t1, t0], -1) if torch.is_tensor(obs) else np.concatenate([g, t1, t0], -1)


# ------------------------------------------------------------------ NumPy policy (no PyTorch needed to fly)
class NumpyPolicy:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.w = {k: z[k] for k in z.files}
        self.arch = str(self.w["arch"]); self.battery_obs = str(self.w["battery_obs"])

    def _norm(self, x, name):
        return np.clip((x - self.w[name + "__mean"]) / np.sqrt(self.w[name + "__var"] + 1e-4), -8.0, 8.0)

    def _mlp(self, x, name, n):
        for i in range(n):
            x = x @ self.w[f"{name}__{2 * i}__weight"].T + self.w[f"{name}__{2 * i}__bias"]
            if i < n - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))
        return x

    def __call__(self, obs, env=None):
        """Deterministic action (the mean) for observations (n, N_OBS)."""
        obs = np.asarray(obs, float)
        g = self._norm(obs[..., :N_GLOB], "norm_g")
        t = self._norm(obs[..., N_GLOB:].reshape(*obs.shape[:-1], 2, N_TOK), "norm_t")
        if self.arch == "mlp":
            return self._mlp(np.concatenate([g, t.reshape(*t.shape[:-2], -1)], -1), "body", 3)
        eg = self._mlp(g, "enc_g", 2); et = self._mlp(t, "enc_t", 2)
        egx = np.broadcast_to(eg[..., None, :], et.shape[:-1] + (eg.shape[-1],))
        h = self._mlp(np.concatenate([et, et[..., ::-1, :], egx], -1), "mix", 2)
        beta = self._mlp(h, "head_d", 1)[..., 0]
        team = self._mlp(np.concatenate([h.sum(-2), eg], -1), "head_t", 2)
        return np.concatenate([team, beta], -1)
