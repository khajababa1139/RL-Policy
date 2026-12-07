"""Tests for the delivery study (v2). Run:  python -m pytest tests/test_delivery.py -q"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
from cfload import params, battery
from cfload.team import Team, BatteryBelief, forecast, static_share, loaded_voltage, power_from_thrust, N_OBS, N_GLOB, N_TOK, TOK_BATT
from cfload.delivery import DeliveryEnv, sample_delivery
from cfload.scripted import Scripted

C = params.load_delivery()


def make(n, kind="matched", wind=0.0, seed=1, **kw):
    return DeliveryEnv(n, seed=seed, cfg=C, sampler=lambda k, rng: sample_delivery(k, rng, C, kind, wind), **kw)


def test_scripted_manager_delivers_one_leg():
    env = make(2); pol = Scripted(share="equal"); o = env.obs(); got = np.zeros(2, bool)
    for _ in range(140):
        o, r, d, info = env.step(pol(o, env), auto_reset=False)
        got |= info["delivered"]
        assert not (info["crash"] | info["fail_air"]).any()
    assert got.all()


def test_cable_angles_set_the_load_share():
    env = make(1); beta = np.deg2rad([[20.0, 40.0]]); meas = []
    for i in range(190):
        v = np.array([[0.0, 0.0, 0.3 if env.pL[0, 2] < 0.3 else 0.0]])
        env.step(env.team.encode(v, np.zeros(1), beta, np.zeros(1, bool)), auto_reset=False)
        if i > 150: meas.append(env.tensions()[1][0])
    assert abs(np.mean(meas) - static_share(beta)[0]) < 0.03


def test_belief_filter_finds_charge_and_resistance():
    """Synthetic discharge with a load that changes: the filter must find a pack it was not told about."""
    rng = np.random.default_rng(0); z_true, r_true, q = 0.62, 0.155, 0.31
    bf = BatteryBelief(1, C, nd=1); z = z_true
    for i in range(500):
        T = 0.46 + 0.15 * (np.sin(i / 20.0) > 0)
        P = power_from_thrust(np.array([[T]]), C)
        I, V = battery.load(np.array([[z]]), P, np.array([[r_true]]), C)
        z -= float(I[0, 0]) * 0.08 / (3600 * q)
        bf.update(V + 0.01 * rng.standard_normal((1, 1)), P, 0.08)
    assert abs(bf.z[0, 0] - z) < 0.06 and abs(bf.r[0, 0] - r_true) < 0.02


def test_forecast_margin_shrinks_with_charge_and_resistance():
    T = np.array([0.61])
    hi = forecast(np.array([0.9]), np.array([0.11]), T, C); lo = forecast(np.array([0.5]), np.array([0.11]), T, C)
    old = forecast(np.array([0.9]), np.array([0.16]), T, C)
    assert hi[0, 0] > lo[0, 0] and hi[0, 0] > old[0, 0] and hi[0, 3] >= lo[0, 3]


def test_battery_blind_observation_hides_every_battery_number():
    env = make(2, kind="aged", battery_obs="none")
    o = env.obs().reshape(2, -1)
    tok = o[:, N_GLOB:].reshape(2, 2, N_TOK)
    assert np.all(tok[:, :, TOK_BATT:] == 0.0) and o.shape[1] == N_OBS


def test_network_treats_the_two_drones_alike():
    torch = pytest.importorskip("torch")
    from cfload.capnet import CapNet, swap_drones
    torch.manual_seed(0); net = CapNet("equiv")
    for p in net.parameters(): torch.nn.init.normal_(p, std=0.2)
    x = torch.randn(16, N_OBS)
    a = net.mean(x); b = net.mean(swap_drones(x))
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-4) and torch.allclose(a[:, 5:], b[:, [6, 5]], atol=1e-4)


def test_numpy_policy_matches_torch(tmp_path):
    torch = pytest.importorskip("torch")
    from cfload.capnet import CapNet, NumpyPolicy
    for arch in ("equiv", "mlp"):
        torch.manual_seed(1); net = CapNet(arch); net.update_norm(torch.randn(200, N_OBS) * 2 + 0.5)
        w = net.export(); w["battery_obs"] = "forecast"; f = str(tmp_path / f"{arch}.npz"); np.savez(f, **w)
        x = np.random.default_rng(0).standard_normal((8, N_OBS))
        ref = net.mean(torch.as_tensor(x, dtype=torch.float32)).detach().numpy()
        assert np.abs(NumpyPolicy(f)(x) - ref).max() < 1e-4


def test_ground_station_core_reproduces_simulator_setpoints(tmp_path):
    torch = pytest.importorskip("torch")
    from cfload.capnet import CapNet
    from deploy.sim_in_the_loop import fly
    torch.manual_seed(2); net = CapNet("equiv")
    w = net.export(); w["battery_obs"] = "forecast"; f = str(tmp_path / "p.npz"); np.savez(f, **w)
    r = fly(f, "aged", 3.0, max_steps=40, verbose=False)
    assert r["mismatch"] < 1e-9


def test_training_runs_and_resumes(tmp_path):
    pytest.importorskip("torch")
    from cfload.ppo_torch import train, export_numpy
    out = str(tmp_path / "run")
    train(out, n_envs=8, horizon=8, iters=1, minibatches=2, save_every=1, device="cpu", nthread=2, log=lambda s: None)
    train(out, n_envs=8, horizon=8, iters=2, minibatches=2, save_every=1, device="cpu", nthread=2, resume=True, log=lambda s: None)
    export_numpy(os.path.join(out, "ckpt.pt"), os.path.join(out, "policy.npz"))
    assert os.path.exists(os.path.join(out, "policy.npz")) and len(open(os.path.join(out, "log.csv")).read().splitlines()) == 3
