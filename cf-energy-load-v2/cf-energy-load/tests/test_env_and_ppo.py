import numpy as np
from cfload import params, managers, ppo
from cfload.env import PairEnv, rollout

SHORT = {"scenarios.soc0": [0.30, 0.45]}       # short flights so the tests stay quick


def test_observation_and_step():
    env = PairEnv(4, seed=0)
    o, r, d, info = env.step(np.full(4, 0.5), np.full(4, 0.5))
    assert o.shape == (4, env.n_obs) and np.isfinite(o).all() and np.isfinite(r).all()


def test_flights_end_by_landing_and_are_reproducible():
    c = params.load(**SHORT)
    a = rollout(managers.build("volt", c), "random", 0.0, n=4, seed=3, cfg=c)
    b = rollout(managers.build("volt", c), "random", 0.0, n=4, seed=3, cfg=c)
    assert not a["crash"].any() and np.median(a["t"]) > 5.0      # a flight may be refused at take-off (too little charge)
    assert np.allclose(a["dist"], b["dist"])


def test_ppo_smoke(tmp_path):
    c = params.load(**SHORT)
    out = str(tmp_path / "p.pkl")
    h = ppo.train("residual_volt", steps=2 * 8 * 16, n_envs=8, horizon=16, out=out, base=dict(managers.DEFAULTS["volt"]), cfg=c,
                  save_every=1, log=lambda s: None)
    assert len(h) == 2
    r = rollout(ppo.load_policy(out, c), "matched", 0.0, n=2, seed=1, cfg=c)
    assert np.isfinite(r["dist"]).all()
