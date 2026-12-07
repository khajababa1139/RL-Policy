"""The GPU (MJX) environment must reproduce the reference environment. Runs on the CPU too (slowly: ~1.5 min).
Run:  python -m pytest tests/test_mjx.py -q"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
pytest.importorskip("jax"); pytest.importorskip("mujoco.mjx")
from cfload import params
from cfload.delivery import DeliveryEnv, sample_delivery
from cfload.scripted import Scripted
from cfload.mjx_env import MjxDeliveryEnv, N_MASS


def test_gpu_environment_matches_reference():
    """Same missions, same actions, no sensor noise: both simulators must fly the same flight (lift-off included)."""
    c = params.load_delivery()
    for k in c["noise"]: c["noise"][k] = 0.0
    levels = np.linspace(*c["scenarios"]["payload"], N_MASS)

    def smp(k, rng):
        sc = sample_delivery(k, rng, c, "aged", 3.0); sc["TI"][:] = 0.0; sc["mL"][:] = levels[[3, 12]]; sc["delay"][:] = [1, 4]; return sc
    ref = DeliveryEnv(2, seed=5, cfg=c, sampler=smp)
    gpu = MjxDeliveryEnv(2, seed=0, cfg=c, scenario={k: v.copy() for k, v in ref.sc.items()})
    assert np.abs(ref.obs() - gpu.obs()).max() < 1e-4
    pol = Scripted(share="voltage"); o = ref.obs()
    for i in range(45):
        a = pol(o, ref)
        o, r, d, info = ref.step(a, auto_reset=False); o2, r2, d2, info2 = gpu.step(a, auto_reset=False)
        assert np.abs(ref.pL - gpu.v["pL_true"]).max() < 2e-3 and np.abs(ref.p - gpu.v["p_true"]).max() < 2e-3
        assert np.abs(ref.Vf - gpu.v["Vbat"]).max() < 5e-3 and np.abs(r - r2).max() < 2e-2 and (d == d2).all()
    assert ref.pL[:, 2].max() > 0.2                                    # the load was actually lifted during the comparison


def test_gpu_environment_resets_and_keeps_running():
    env = MjxDeliveryEnv(32, seed=1); rng = np.random.default_rng(0); ended = 0
    for _ in range(25):
        o, r, d, info = env.step(0.6 * rng.standard_normal((32, 7))); ended += int(d.sum())
        assert np.isfinite(o).all() and np.isfinite(r).all() and o.shape == (32, env.n_obs) and env.priv().shape == (32, env.n_priv)
    assert ended > 0 and env.t.min() < 1.0                             # some missions ended and were restarted
