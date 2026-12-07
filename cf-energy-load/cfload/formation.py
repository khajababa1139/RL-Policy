"""Cable-force allocation: turn a load share into the two cable forces and directions."""
import numpy as np


def lam_table(l, d):
    """Internal (horizontal) cable force per unit payload weight that gives horizontal drone
    separation d when drone 0 carries the vertical share s."""
    s = np.linspace(0.05, 0.95, 181)
    lo = np.zeros_like(s); hi = np.full_like(s, 20.0)
    for _ in range(60):
        m = 0.5 * (lo + hi)
        g = l * (m / np.sqrt(m * m + s * s) + m / np.sqrt(m * m + (1 - s) ** 2)) - d
        hi = np.where(g > 0, m, hi); lo = np.where(g > 0, lo, m)
    return s, 0.5 * (lo + hi)


def cable_forces(F, s, table):
    """Split the total cable force F (n,3) wanted on the payload. Drone 0 sits on +x.
    Returns forces (n,2,3) and unit directions (n,2,3) from the payload to each drone."""
    ex = np.array([1.0, 0.0, 0.0])
    lam = np.interp(s, table[0], table[1]) * np.maximum(F[:, 2], 1e-4)
    Fi = np.stack([s[:, None] * F + lam[:, None] * ex, (1 - s)[:, None] * F - lam[:, None] * ex], 1)
    return Fi, Fi / np.linalg.norm(Fi, axis=-1, keepdims=True)
