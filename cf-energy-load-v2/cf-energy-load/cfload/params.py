"""Load the single configuration file. Every physical number comes from here."""
import copy, os
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = os.path.join(ROOT, "config", "default.yaml")


DELIVERY = os.path.join(ROOT, "config", "delivery.yaml")


def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a


def load_delivery(**over):
    """Config for the delivery study: default.yaml with delivery.yaml merged over it."""
    return load(extra=DELIVERY, **over)


def load(path=None, extra=None, **over):
    """Return the config as a nested dict. Overrides use dotted keys: load(**{"payload.mass": 0.03})."""
    with open(path or DEFAULT) as f:
        c = yaml.safe_load(f)
    c = copy.deepcopy(c)
    if extra:
        with open(extra) as f:
            _merge(c, yaml.safe_load(f))
    for k, v in over.items():
        d = c
        parts = k.replace("__", ".").split(".")
        for p in parts[:-1]:
            d = d[p]
        if parts[-1] not in d:
            raise KeyError(k)
        d[parts[-1]] = v
    return c


def drone_mass(c):
    return c["drone"]["mass_airframe"] + c["drone"]["marker_mass"]
