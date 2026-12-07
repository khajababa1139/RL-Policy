"""Figure-eight payload reference and the curvature-limited speed profile."""
import numpy as np


def ref(th, c):
    """Position and first/second derivatives with respect to the path phase th."""
    p = c["path"]; A, B = p["A"], p["B"]
    r = np.stack([A * np.sin(th), B * np.sin(2 * th), np.full_like(th, p["z"])], -1)
    d1 = np.stack([A * np.cos(th), 2 * B * np.cos(2 * th), np.zeros_like(th)], -1)
    d2 = np.stack([-A * np.sin(th), -4 * B * np.sin(2 * th), np.zeros_like(th)], -1)
    return r, d1, d2


def curvature(th, c):
    _, d1, d2 = ref(th, c)
    return np.abs(d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]) / np.linalg.norm(d1, axis=-1) ** 3


def lap_length(c, n=4000):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return float(np.linalg.norm(ref(th, c)[1], axis=-1).mean() * 2 * np.pi)


def speed_profile(c, v_hi, a_lat, a_lon=0.4, n=720):
    """v(th) = min(v_hi, sqrt(a_lat / curvature)), then backward/forward passes so that
    braking and acceleration stay within a_lon."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    sp = np.linalg.norm(ref(th, c)[1], axis=-1)
    ds = sp * (2 * np.pi / n)
    v = np.minimum(v_hi, np.sqrt(a_lat / np.maximum(curvature(th, c), 1e-6)))
    for _ in range(2):
        for i in range(n - 1, -1, -1):
            v[i] = min(v[i], np.sqrt(v[(i + 1) % n] ** 2 + 2 * a_lon * ds[i]))
        for i in range(n):
            v[(i + 1) % n] = min(v[(i + 1) % n], np.sqrt(v[i] ** 2 + 2 * a_lon * ds[i]))
    return th, v
