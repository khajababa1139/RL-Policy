from cfload import params
import p2_pair as p2

C = params.load(**p2.HOVER)


def test_hover_and_push_recovery():
    h = p2.hover(C)
    assert not h["terminated"]
    assert h["rms_before_push_cm"] < 1.0 and h["rms_last_3s_cm"] < 1.0


def test_commanded_share_is_delivered():
    out = p2.share_test(C)
    for s in ("0.3", "0.5", "0.7"):
        assert abs(out[s]["measured"] - float(s)) < 0.03


def test_figure_eight_with_payload():
    r = p2.figure_eight(C, speeds=(0.6,), T=25.0)["0.6"]
    assert r["ended"] is None and r["rms_cm"] < 5.0
