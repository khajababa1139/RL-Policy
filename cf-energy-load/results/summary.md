# Simulated comparison of load managers

All numbers are **simulated** (MuJoCo). Payload 30 g, 8 flights per scenario, same scenarios and seeds for every manager.
Assumed parameters (pack resistance, thrust vs voltage, power curve, marker-pack mass, wind-wall geometry) are listed in config/default.yaml.

## Distance carried per charge (m), wind wall 0 m/s

| Manager | Matched packs (both new, full) | One pack starts at 70 % | One aged pack | Aged pack full, healthy pack at 75 % |
|---|---|---|---|---|
| Equal share | 146 | 91 | 68 | 68 |
| Balance state of charge | 146 | 107 | 68 | 40 |
| Balance loaded voltage | 145 | 105 | 103 | 84 |
| Voltage + path-speed rule | 187 | 140 | 132 | 103 |

## Distance carried per charge (m), wind wall 4 m/s

| Manager | Matched packs (both new, full) | One pack starts at 70 % | One aged pack | Aged pack full, healthy pack at 75 % |
|---|---|---|---|---|
| Equal share | 143 | 88 | 61 | 61 |
| Balance state of charge | 143 | 103 | 61 | 34 |
| Balance loaded voltage | 142 | 102 | 98 | 78 |
| Voltage + path-speed rule | 184 | 139 | 129 | 93 |

## Flight time (s) / mean payload error (cm) / flights ended by the thrust limit, no wind

| Manager | Matched packs (both new, full) | One pack starts at 70 % | One aged pack | Aged pack full, healthy pack at 75 % |
|---|---|---|---|---|
| Equal share | 209 / 2.5 / 0 % | 130 / 2.5 / 0 % | 98 / 2.5 / 0 % | 98 / 2.5 / 0 % |
| Balance state of charge | 209 / 2.5 / 0 % | 153 / 2.5 / 0 % | 98 / 2.5 / 0 % | 57 / 2.5 / 100 % |
| Balance loaded voltage | 208 / 2.5 / 25 % | 150 / 2.5 / 0 % | 147 / 2.5 / 0 % | 121 / 2.5 / 12 % |
| Voltage + path-speed rule | 195 / 3.2 / 100 % | 146 / 3.2 / 50 % | 138 / 3.2 / 50 % | 108 / 3.2 / 100 % |

## Held-out training distribution (32 paired flights; score = metres minus tracking penalty)

| Manager | Score | Distance (m) | Crash rate | Difference vs best rule (Voltage + path-speed rule), 95 % interval |
|---|---|---|---|---|
| Equal share | 36.1 | 37.1 | 0.0 % | -22.08 [-28.86, -15.55] |
| Balance state of charge | 36.2 | 37.2 | 0.0 % | -22.05 [-28.51, -15.77] |
| Balance loaded voltage | 46.9 | 48.4 | 0.0 % | -11.28 [-15.92, -6.90] |
| Voltage + path-speed rule | 58.2 | 59.6 | 0.0 % | +0.00 [+0.00, +0.00] |

## Verdict

No trained policies found in results/policies/ - rules only. Train with scripts/train.py, then rerun this script.
