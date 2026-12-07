# Simulation study: is RL needed for energy-aware two-Crazyflie load carrying?

Date: 2026-12-06. Code: `cf_load_sim.zip` (numpy only; `sim.py`, `managers.py`, `ppo.py`, `evaluate*.py`, `plots.py`).

## Verdict

In this simulation RL was **not necessary**. Three RL variants (10 M steps each, two seeds for the last) all finished below a 3-parameter classical rule. The gains come from two ideas that need no learning:

1. **Balance loaded pack voltage, not state of charge.** One line of feedback: `share = 0.5 + 1.0 * (V1 - V2)`.
2. **Curvature-limited speed profile**, derated as the weaker pack's voltage falls.

The wind wall did not create an advantage for RL at any speed tested.

## Setup

| Item | Value | Source |
|---|---|---|
| Drone | Crazyflie 2.1 Brushless, 40 g (37 g with guards + deck/LED) | Bitcraze datasheet |
| Max thrust | 30 g per motor, 1.177 N total, scaled with (V/3.9)^2 | datasheet; voltage scaling is an assumption |
| Thrust-vector lag | 80 ms (50 ms motor constant + attitude loop) | Gräfe et al. 2026 |
| Power | P = 0.5 W + 33.6 * T^1.5 (5 g/W at 32 g, about 10 min hover at 37 g) | fitted to Bitcraze figures |
| Battery | 350 mAh 1S, OCV curve, R = 0.11 ohm new / 0.15 ohm aged, cut-off 3.0 V loaded | **resistance is an assumption** |
| Payload | 40 g point mass (30 to 50 g in training), two 0.5 m cables, drones 0.5 m apart | chosen |
| Arena | 4 x 3 x 2 m mocap volume; figure-eight 2.6 x 1.0 m, payload at 0.85 m, drones near 1.3 m | pit |
| Wind wall | 1 m wide jet across the pit centre, 0 to 6 m/s, 15 % turbulence | assumption |
| Low-level control | same for every manager: formation PD + cable-force feedforward + swing damping | this study |
| Manager | 5 Hz, chooses load share (0.2 to 0.8) and path speed (0.3 to 1.6 m/s) | compared |
| Landing | supervisor lands when a pack is below 3.0 V or a drone has no thrust headroom | this study |

Metric: metres of payload transport per charge. Tuning and RL reward also penalise payload tracking error above 6 cm.

## Results (distance per charge, m; no wind / 4 m/s wind)

| Manager | Matched packs | One pack at 70 % | One aged pack | Aged full + healthy 75 % |
|---|---|---|---|---|
| Equal share, 0.9 m/s | 194 / 192 | 121 / 121 | 91 / 89 | 91 / 89 |
| Balance SoC (nominal model) | 194 / 192 | 136 / 135 | 91 / 88 | 69 / 65 |
| Balance loaded voltage | 194 / 192 | 143 / 141 | 143 / 140 | 116 / 114 |
| Voltage + path-speed rule | **226 / 224** | **164 / 162** | **165 / 161** | **133 / 128** |
| RL from scratch (PPO) | 206 / 200 | 156 / 150 | 152 / 144 | 117 / 116 |
| RL on top of voltage rule | 207 / 197 | 159 / 149 | 162 / 151 | 124 / 116 |
| RL on top of path-speed rule | 194 / 196 | 153 / 153 | 156 / 152 | 118 / 118 |
| Best fixed share + speed (hindsight) | 202 / 200 | 150 / 149 | 140 / 138 | 106 / 102 |

Held-out randomised scenarios (160 flights, random packs, payload and wind; score = distance minus tracking penalty):

| Manager | Score | Difference vs path-speed rule (95 % CI, paired) |
|---|---|---|
| Equal share | 43.5 | -32.4 [-35.6, -29.2] |
| Balance loaded voltage | 64.6 | -11.3 [-12.5, -10.2] |
| Voltage + path-speed rule | 75.9 | reference |
| RL from scratch | 68.9 | -7.1 [-8.5, -5.6] |
| RL on voltage rule | 73.1 | -2.8 [-4.1, -1.6] |
| RL on path-speed rule (2 seeds) | 74.6, 74.4 | -1.3 [-2.6, 0.0], -1.5 [-2.8, -0.1] |

## What the numbers say

- **Energy-aware sharing is worth a lot.** With one aged pack, voltage balancing alone gives +58 % distance (91 to 143 m).
- **Balancing SoC is the wrong target.** It loads the aged pack because it has more charge, the voltage collapses, and the flight ends earlier than equal share (69 vs 91 m).
- **RL rediscovered both classical ideas**: it shifted load off the sagging pack and learned about 1.2 m/s on straights and 0.6 m/s in turns. It did not find anything beyond them.
- **RL on top of the best rule made it slightly worse** on the combined score. It flew slower with half the tracking error (1.9 vs 3.7 cm) and up to 10 % longer flight time, which is a different trade-off, not a better one.
- **Wind wall**: up to 4.5 m/s costs every manager 1 to 5 % and doubles tracking error (3 to 6 cm). At 6 m/s all managers lose about 40 %. Rankings do not change.

## Why wind does not help RL here

Drag on a 40 g drone at 4 m/s is about 0.08 N against 0.6 N of thrust, so the energy cost is small, and the manager only controls share and speed. Wind would matter more if (a) the policy controlled formation orientation relative to the jet, (b) RL replaced the low-level controller, as in CrazyMARL, or (c) real rotor aerodynamics in cross-flow change hover power, which this model ignores.

## Limits of this study

- Pack resistance and thrust-vs-voltage are assumptions; the size of every gain depends on them.
- No downwash on the payload, no rotor wake interaction, no translational lift in wind.
- Drones are point masses with a lagged thrust vector; attitude dynamics are not simulated.
- PPO is a small numpy implementation (2 x 64 tanh, 10 M steps). Longer training could close the gap to the rule; nothing here suggests it would pass it.
- Fixed scenarios use 40 flights each, hindsight grid 16; the random set uses 160.
- Route planning was not simulated: the jet spans the pit, so "path planning" here means the speed profile along a fixed lap.

## Suggested next steps

1. Bench-measure the two things the result hinges on: pack resistance (voltage sag vs thrust at several charge levels, both packs) and power vs thrust.
2. Hover in the wind wall at several speeds and log power, to see whether cross-flow raises or lowers it.
3. Fly equal share vs voltage balancing with one deliberately worn or part-charged pack. That is the cheapest experiment that can confirm the largest effect.
4. Reframe the contribution: voltage-headroom load allocation with experimental validation, with RL as a comparator. Keep RL for where rules have no handle (low-level control in wind, formation orientation).
