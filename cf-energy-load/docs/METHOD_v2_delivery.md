# Delivery study (v2): method, code map, and what has and has not been verified

Written 2026-12-07. This file is self-contained: hand it to another chat or model together with the repository.
Everything numeric in "Results so far" comes from the MuJoCo simulation in this repository with **assumed** battery, thrust
and wind parameters. Nothing has been flown. No trained policy exists yet: training is the next step, on the HPC.

---

## 1. The task

Two Crazyflie 2.1 Brushless drones (with guards; one 350 mAh flight pack each; a second pack is carried as dead weight
for the motion-capture marker and is never read) carry a cable-suspended load in a 4 × 3 × 2 m pit.

One mission = one charge:

1. the load lies on the floor at A, cables slack, drones hovering above it;
2. lift, carry to B, set it down on the floor (within 10 cm, at rest) → one delivery;
3. B becomes the pick-up point and A the goal; repeat;
4. the mission ends when the policy **stops** (load on the floor), or when a pack / a thrust limit ends it.

Ending with the load in the air or with a crash is a failed mission. The policy receives a goal, never a trajectory.
The pit is empty; a wind wall blows a jet across part of it in some missions. The two packs differ in charge,
resistance and capacity; in half of the training missions one pack is drawn from an aged range.

Measured outcome: **deliveries per charge**, failed missions, lowest voltage, time at the thrust limit.

## 2. What is new in the method

Working name: **CAP-Net** (capability-aware policy). Four parts; each has precedents on its own, the combination and
the question it answers are the contribution.

| Part | What it does | Where |
|---|---|---|
| Battery belief filter | Per drone, an extended Kalman filter estimates state of charge and pack resistance from voltage and thrust alone. No pack is labelled "aged"; the filter finds it in flight. | `cfload/team.py: BatteryBelief` |
| Thrust-envelope forecast | From the belief, in closed form: thrust margin 10 / 30 / 60 s ahead at the carrying thrust, time until the pack can no longer carry, margin for a sudden extra demand. This is the quantity that decides whether one more leg is safe. | `cfload/team.py: forecast` |
| Symmetric network | One shared encoder reads each drone's token (motion, thrust, belief, forecast). A per-drone head outputs that drone's cable angle; a team head outputs the team actions. Swapping the drones swaps the two cable angles and changes nothing else, by construction. | `cfload/capnet.py: CapNet` |
| Configuration-space action | The policy commands the load's velocity, the formation's turn rate, a stop flag and **one cable angle per drone**. The drone flying more directly above the load carries more: share₀ = tan β₁ / (tan β₀ + tan β₁). Height, spacing, who is upwind, who takes the braking load all follow from these. | `cfload/team.py: Team.act / advance` |

Training uses a critic that also sees what no sensor provides (true charge, resistance, capacity, wind, load mass).

**Honest positioning.** Battery-aware RL exists for one Crazyflie (Sanchez Roncero et al., arXiv 2609.37316: filtered
voltage as input). State-of-charge-based lift sharing exists for two multirotors on a rigid beam with a classical
controller (Mohiuddin et al. 2020). Capability-aware multi-robot RL exists with fixed capabilities (Cap-Comm, CASH).
CrazyMARL trains cable-load transport with thrust-limit randomisation and no battery input. Not found in the search so
far: a learned multi-drone load-carrying policy whose inputs are an online battery belief and a thrust forecast per
drone, with the load share as an action, tested with mismatched packs. The literature search was not exhaustive.
Whether the learned policy beats a tuned classical manager is **open**; the earlier figure-eight study found a tuned
voltage rule as good as RL at the slow decision level. This study is built so that either outcome is a result.

## 3. Simulation

MuJoCo 3.17, 250 Hz physics, many environments in parallel, in two interchangeable backends:

| Backend | Physics | Everything around the physics | Used for |
|---|---|---|---|
| `cpu` | C MuJoCo on CPU threads (`mujoco.rollout`) | NumPy (`cfload/delivery.py`, `cfload/team.py`) | reference, evaluation, ground station, training without a GPU |
| `mjx` | MuJoCo MJX, compiled by JAX for the GPU | JAX port of the same code (`cfload/mjx_env.py`); one policy step of all environments is one compiled GPU call | training on the GPU |

The two were compared on identical missions with identical actions and no sensor noise (`tests/test_mjx.py`): over 40 s
of flight with three to four deliveries each, positions agree within 2.5 mm, voltages within 2 mV, delivery counts and
mission endings are identical. Policies trained on `mjx` are evaluated on `cpu`, so every reported result also crosses
from one simulator to the other. The networks train in PyTorch on the same GPU; observations cross from JAX to PyTorch
through host memory once per policy step. On `mjx` the payload mass takes one of 16 levels across the same range.

Model: `cfload/model.py: delivery_xml` → `models/delivery.xml` (two free-body drones, load sphere with floor contact, two
cables as length-limited tendons, a marker for the goal).

| Rate | What | File |
|---|---|---|
| 12.5 Hz | policy: observation → action | `cfload/capnet.py` |
| 125 Hz | team decoder: action → position, velocity, acceleration set-point per drone; set-points reach the drone 8–32 ms late | `cfload/team.py`, `cfload/delivery.py: _outer` |
| 125 Hz | position controller per drone (knows nothing about the cable; its integrator takes up the load) | `cfload/delivery.py: _outer` |
| 250 Hz | attitude control, mixer, rotor lag, battery, wind, physics | `cfload/delivery.py: _inner`, `cfload/lowlevel.py`, `cfload/battery.py` |

Battery: open-circuit voltage table, resistance rising at low charge, power from thrust, terminal voltage from the
power balance, per-motor thrust ceiling ∝ V², cut-off at 3.0 V (1 s filtered). More thrust → more current → lower
voltage → lower ceiling.

Wind: a jet across the pit (random centre, width, height and speed, with turbulence), acting on drones and load by drag.

Randomised per mission (`config/delivery.yaml: scenarios, lowlevel, noise`): start charge 45–100 %, resistance
0.09–0.13 Ω (aged 0.13–0.16 Ω), capacity 300–360 mAh (aged 270–320), thrust ceiling 94–100 %, load 20–35 g, wind 0 or
1–4.5 m/s, position-controller bandwidth, damping, integrator and delay, start and goal, formation heading, sensor noise,
thrust-estimate bias ±8 %.

**Assumed, not measured:** pack resistance and its rise at low charge, the open-circuit curve, power-vs-thrust law,
thrust ceiling vs voltage, cut-off behaviour, marker-pack mass (10 g), drag coefficients, jet shape, the position
controller's response. With these values the thrust margin with a 30 g load is thin (roughly 20 % at half charge with
a healthy pack, less with an aged one); if the real drones have more margin, the battery effect will be smaller than
simulated.

Mission endings (`cfload/delivery.py: step`): `stopped` (policy's decision, load on the floor), `safe_end` (pack or
thrust limit with the load on the floor), `fail_air` (same with the load in the air), `crash`, `timeout`.
"Thrust limit" means the commanded thrust stayed within 0.02 N of the ceiling for about half a second.

Reward: progress of the load toward the goal (potential-based, includes lowering it near the goal), +5 to +8 per
delivery (more for accuracy), −25 for a failure in the air, −40 for a crash, small costs for hard touchdowns, dragging
the load, time and action changes. Stopping is free.

## 4. Team interface (identical in simulation and on the ground PC)

Action, 7 numbers (network output, tanh applied in `Team.act`):

| Index | Meaning | Range |
|---|---|---|
| 0–2 | velocity of the commanded load point | ±1.5 m/s horizontal, ±0.6 m/s vertical |
| 3 | formation turn rate | ±1.2 rad/s |
| 4 | stop: positive for 4 policy steps (0.32 s) with the load on the floor ends the mission | |
| 5, 6 | cable angle from vertical, drone 0 and drone 1 | 17.5° to 50° |

Decoder (`Team.advance`): the commanded load point follows the velocity command with limited acceleration and jerk, stays
on a leash around the measured load and inside the pit; the cable frame tilts with the commanded acceleration; swing
damping is added as a consistent position / velocity / acceleration correction; cable angles change at a limited rate.

Observation, 109 numbers = global (27) + one token per drone (41):

- global: load position and velocity, on-floor flag, goal relative to the load (coarse and fine), commanded point
  relative to the load and to the goal, lifted-this-leg flag, stop progress, previous team action;
- token: drone position relative to the load, velocity, tilt (the sense of wind), thrust fraction, set-point error,
  cable angle, previous cable-angle action, then the battery block:
  `[14:16]` filtered voltage, present headroom · `[16:20]` belief (charge, resistance, their uncertainties) ·
  `[20:25]` forecast · `[25:41]` 8 s history of voltage and power.

Ablations zero parts of the battery block (`battery_obs`): `none` (battery-blind), `voltage`, `history`, `belief`,
`forecast` (belief + forecast = CAP-Net). The layout never changes.

## 5. Training

`cfload/ppo_torch.py`: PPO, γ = 0.999, λ = 0.95, 2048 environments × 128 steps per update, 4 epochs × 8 minibatches,
reward scaled by the running return deviation, observation normalisation (token statistics pooled over both drones),
time limits bootstrapped, checkpoints with resume. Physics on CPU threads, networks on the GPU when there is one.

Warm start (default in `run_delivery.sh`, 3000 policy steps per environment): the actor first imitates the tuned
classical manager. In round 1 the classical manager flies; in rounds 2 to 5 the network flies and the classical manager
labels the states the network reaches (DAgger); missions run on across rounds so that every phase of a mission,
including its end, is in the data. The imitation-only policy is saved (`warm.pt`, `warm_policy.npz`) and evaluated
next to the trained one, so the evaluation shows what PPO added. Then 20 critic-only updates, then PPO with small
steps (learning rate 1e-4, clip 0.1, action noise 0.1; the stop output keeps noise 0.35 so that stopping is tried).
The actor's input scaling is frozen after the warm start; letting it drift degraded the imitated policy in testing.

Reason for the warm start: with large exploration noise the load cannot be set down within 10 cm and thin thrust
margins are exceeded, so learning from scratch starts in a regime where nothing works. From scratch is available
(`--warm-start 0`); it was only smoke-tested and may not learn the task.

The log prints, per update, reward, deliveries and failures **per minute of simulated flight**. Use those; the
"finished episodes" figures are biased toward missions that ended early.

## 6. Comparisons

| Name | Policy | Purpose |
|---|---|---|
| classical: equal | equal share, stop from forecast | no load shifting |
| classical: voltage_simple | share follows voltage difference, stop on a voltage threshold | no battery model at all |
| classical: voltage | share follows voltage difference, stop and speed from forecast | strongest classical manager |
| blind | learned, `battery_obs none` | the CrazyMARL way: robust by randomisation |
| voltage | learned, filtered voltage only | the single-drone literature's input |
| history | learned, voltage + history, no model | can the network do the filter's job itself |
| belief | learned, belief without forecast | value of the forecast |
| full | learned, belief + forecast, symmetric network | CAP-Net |
| full_mlp | same inputs, plain network | value of the symmetric structure |

Classical managers are tuned on the training distribution (`scripts/tune_scripted.py`) before any comparison.
All policies fly identical missions (`scripts/eval_delivery.py`): matched packs / one at 70 % / one aged / aged-full
with healthy-at-75 %, each with and without wind, plus the training distribution. Differences are reported with a
paired bootstrap interval against the best classical manager. **A claim that learning helps needs an interval that
excludes zero.**

Questions the runs answer: (H1) battery-aware beats battery-blind with mismatched packs; (H2) belief + forecast beats
raw voltage; (H3) the symmetric network learns faster or better than a plain one; (H4) any learned policy beats the
best classical manager. H4 may well fail.

## 7. Results so far (simulation, sandbox, 2 CPU cores)

Physics and interface checks (`scripts/d1_checks.py`), classical managers flying:

| Check | Result |
|---|---|
| One leg (2.8 m, lift, carry, set down), no wind | 4 of 4 delivered, 8.1 s, 1.0 cm set-down error |
| Same with a 4 m/s jet | 4 of 4 delivered, 8.9 s, 1.7 cm |
| Load share from cable angles 20°/35° | formula 0.658, measured from cable tensions 0.658 |
| Load share from cable angles 20°/45° | formula 0.733, measured 0.733 |
| Belief filter on random packs after 40 s | charge error 0.018, resistance error 0.008 Ω (prior spread 0.04 Ω) |
| Payload swing after a 1 m/s move across the formation axis stops | peak 8 cm while braking (12 cm without swing damping), under 0.5 cm two seconds later |

Full missions, **untuned** classical manager (voltage share, forecast stop), 12 missions each, no wind:

| Missions | Deliveries per charge | Ended how |
|---|---|---|
| Matched full packs | 19.6 | all stopped by the manager's own decision |
| One aged pack | 12.6 | 83 % failed in the air (stop rule too late for the weak pack) |
| Training distribution | 6.8 | 75 % failed in the air, 8 % crashed |

With one aged pack and no stop rule active (8 missions, earlier in the build): equal share 10.5 deliveries,
voltage share 12.6. About 8 to 15 % of training missions allow no delivery at all (pack too weak to lift the load).
There is room above the untuned managers; how much of it a tuned classical manager takes is not yet known
(`scripts/tune_scripted.py` was only run as a 2-candidate test here).

Learning pipeline (tiny runs: 96 to 128 environments, under 1 M steps; one HPC run is about 150 times larger):

- after the warm start the network delivers at the classical manager's rate: 7.1 to 7.5 deliveries per minute of
  flight against 5.9 for the classical manager flying with action noise (final build, 96 environments);
- with the input scaling frozen and training noise switched on, it delivered 4 to 5.5 times per minute with no downward
  drift through the 20 critic-only updates and the first 6 PPO updates (that run ended there);
- an earlier build (input scaling not frozen, larger steps) ran 0.9 M PPO steps: it dipped, recovered, and ended **on par
  with the untuned classical manager, not better** (12 missions: 21.5 vs 19.6 deliveries with matched packs, 11.9 vs 12.6
  with one aged pack, 5.9 vs 6.8 on the training distribution). In another 0.14 M-step run of that earlier build the
  policy got clearly worse than its starting point. Whether PPO improves on the imitated policy at full scale is untested;
  the `full_imitation_only` row in the evaluation answers it;
- learning from scratch: runs without error; not known to learn the task.

Simulation speed here: 4,300 policy steps/s (87,000 physics steps/s) with 256 environments on 2 cores.
`scripts/bench_delivery.py` prints the figure and the hours per run for any machine.

Tests: 21 pass (`tests/`), including: the GPU environment reproduces the reference environment, symmetry of the network, NumPy policy = PyTorch policy, ground-station core
produces exactly the simulator's set-points from the same measurements, battery-blind observation contains no
battery number, training runs and resumes.

**Not verified:** any run on a GPU (the MJX backend included: tested for correctness on a CPU only); training at the intended scale; the tuning script at full size; whether a learned
policy beats the tuned classical manager; anything on hardware.

## 8. Hardware path

`deploy/README.md`. The policy file is plain NumPy. `deploy/core.py` (tested in simulation) is the whole ground-PC
computation; `deploy/ground_station.py` is an untested skeleton for motion capture in and radio out.
The drones keep stock firmware and need a position controller that uses position, velocity and acceleration set-points.
Before flying: fit the battery and thrust model to logged flights and retrain; measure the position-controller response.

## 9. Differences from earlier project documents

- `GAP_methodology_energy_aware_vs_CrazyMARL.md` proposed MJX on the GPU and motor-level or thrust/rate actions.
  MJX is now built (`mjx` backend). The policy still acts at set-point level on the ground PC. Reason: deployable this
  month with stock firmware, and the battery decisions are slow. Cost: the policy cannot use motor-level tricks, and a
  motor-level battery-aware policy remains unexplored.
- `STUDY_PLAN_energy_aware_path_planning.md` (obstacles, route planning) is superseded: the pit is empty.
- The v1 figure-eight study (`cfload/env.py`, `scripts/p*.py`, `run_all.sh`) is unchanged and still runs.

## 10. Run it

```bash
./hpc_setup.sh                     # venv, MuJoCo + MJX, PyTorch, JAX (CUDA 13; CUDA=12 for CUDA 12), tests, backend benchmark
./run_delivery.sh                  # checks → tune classical → 6 training runs → evaluation → figures (resumable)
python scripts/view_delivery.py --policy classical --kind aged --wind 3      # watch (needs a display)
python deploy/sim_in_the_loop.py runs/full/best_policy.npz --kind aged       # fly through the ground-station code
```

Send back: `results/delivery/summary.md`, `results/delivery/*.png`, `runs/*/log.csv`.

Machine use. `scripts/bench_backends.py` (run by `hpc_setup.sh`) measures both backends and writes the choice to
`results/delivery/backend.json`. On the GPU backend the six runs train one after another, each with the whole GPU, and
the benchmark picks the largest batch (4,096 to 32,768 environments) that keeps a run within 3 hours; tuning and
evaluation use all CPU threads. On the CPU backend one run keeps only about a quarter of 20 threads busy (26 % of a
step is single-threaded Python), so three runs train side by side. **The GPU backend has only been run on a CPU here
(JAX without a GPU): its correctness is tested, its speed on a GPU is not measured.**

## 11. File map

| File | Content |
|---|---|
| `config/delivery.yaml` | every number of the delivery study (merged over `config/default.yaml`) |
| `cfload/delivery.py` | reference environment (CPU), scenarios, reward, mission endings, `rollout_delivery` |
| `cfload/mjx_env.py` | the same environment for the GPU (MJX + JAX) |
| `cfload/team.py` | belief filter, forecast, observation, action decoder (shared with the ground PC) |
| `cfload/scripted.py` | classical managers through the same action interface |
| `cfload/capnet.py` | network, critic, NumPy policy |
| `cfload/ppo_torch.py` | PPO, warm start, checkpoints, export |
| `scripts/d1_checks.py`, `tune_scripted.py`, `train_capnet.py`, `eval_delivery.py`, `plots_delivery.py`, `bench_backends.py`, `bench_delivery.py`, `view_delivery.py`, `export_policy.py` | as named |
| `deploy/` | ground-station core, sim-in-the-loop check, hardware skeleton and notes |
| `tests/test_delivery.py`, `tests/test_mjx.py` | 11 tests for this study |
