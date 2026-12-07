import numpy as np
from cfload import params, battery
import p1_single_drone as p1


def test_hover_thrust_and_power():
    h = p1.hover_power(params.load())
    assert abs(h["thrust"] - h["weight"]) < 0.005
    assert abs(h["power"] / h["power_formula"] - 1) < 0.03
    assert h["z_err"] < 0.005


def test_step_response():
    s = p1.step_response(params.load())
    assert s["settle_s"] < 1.5 and s["overshoot_pct"] < 10


def test_figure_eight_tracking():
    assert p1.figure_eight(params.load(), 0.8, 20.0)["rms_cm"] < 3.0


def test_battery_model_matches_datasheet_endurance():
    """Ideal-energy check of the 37 g stock drone: about 10 minutes (datasheet)."""
    c = params.load()
    P = battery.power(np.full(4, 0.037 * 9.81 / 4), c)
    assert 9.0 < c["battery"]["capacity_ah"] * 3.7 / P * 60 < 11.0
    assert battery.f_motor_max(np.array(3.3), c) < battery.f_motor_max(np.array(3.9), c) <= c["drone"]["f_motor_max"] + 1e-9
