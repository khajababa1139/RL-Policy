# cf-energy-load

Two Crazyflie 2.1 Brushless drones carry one cable-suspended load, simulated in MuJoCo. Two studies live here:

- **v2, the delivery study (current):** one learned policy picks the load up, carries it to a goal and sets it down,
  again and again on one charge, choosing how to fly from the state of both batteries, with and without wind.
  Start with **`docs/METHOD_v2_delivery.md`**.
- **v1, the figure-eight study:** a slow manager sets the load split and path speed on a fixed path. Unchanged; described below.

**Everything here is simulation.** Nothing has been tested on hardware. Parameters marked `ASSUMED` in
`config/default.yaml` (pack resistance, thrust against voltage, power curve, marker-pack mass, wind-wall geometry)
drive the size of every result and should be replaced with measurements.

## v2 quick start (training machine)

```bash
./hpc_setup.sh        # venv, MuJoCo + MJX, PyTorch, JAX for CUDA 13 (CUDA=12 ./hpc_setup.sh for CUDA 12), 21 tests,
                      # then measures CPU and GPU simulation speed and chooses the backend
tmux new -s train     # the next command runs for many hours
./run_delivery.sh     # checks → tune classical managers → train 6 policies → evaluate → figures
```

The simulation has two backends that fly the same flights (tested): C MuJoCo on CPU threads, and MuJoCo MJX on the GPU.
`scripts/bench_backends.py` picks the faster one for the machine; `python scripts/bench_backends.py --force mjx` insists
on the GPU. `run_delivery.sh` can be stopped and started again; it resumes. Per-update log lines show reward, deliveries
and failures per minute of simulated flight. When it finishes, send back `results/delivery/summary.md`,
`results/delivery/*.png`, `runs/*/log.csv` and `results/delivery/backend.json`.

| Command | What it does |
|---|---|
| `python scripts/d1_checks.py` | physics and interface checks with classical managers (no learning) |
| `python scripts/tune_scripted.py` | tunes the three classical managers on the training distribution |
| `python scripts/train_capnet.py --name full --warm-start 3000` | trains CAP-Net; see the file header for the ablation runs |
| `python scripts/eval_delivery.py --policies classical runs/full/best_policy.npz` | identical missions for every policy, paired intervals |
| `python scripts/view_delivery.py --policy classical --kind aged --wind 3` | watch a mission (needs a display) |
| `python deploy/sim_in_the_loop.py runs/full/best_policy.npz --kind aged` | fly a policy through the ground-station code |

State on 2026-12-07: simulation, classical managers, network, trainer, export and the ground-station core are built and
tested (21 tests); **no policy has been trained at scale and nothing has been run on a GPU or on hardware** (the GPU
backend is tested for correctness on a CPU; its speed is unmeasured).

---

# v1: figure-eight study

Energy-aware load sharing on a fixed figure-eight path.
A slow manager (10 Hz) sets the load split and the path speed from the two battery voltages; a classical controller
flies the drones. Rule-based managers are compared with PPO-trained ones.

## Platform modelled

- Crazyflie 2.1 Brushless with propeller guards: 37 g (datasheet) + 10 g assumed for the second 350 mAh pack, LED marker and mount = **47 g**.
- **One 350 mAh pack powers the drone.** The second pack powers only the mocap LED: it is dead mass in the model and is never read.
- Four motors, up to 30 g thrust each (datasheet); inertia and 50 ms motor time constant from Graefe et al. 2026.
- Two 0.5 m cables (MuJoCo tendons that pull only when taut), drones 0.5 m apart, payload on a 2.6 x 1.0 m figure-eight
  inside the 4 x 3 x 2 m mocap volume, optional wind-wall jet across the centre.

## Setup (Ubuntu 22.04, Python 3.10)

```bash
sudo apt install python3-venv        # only if missing
./setup.sh                           # creates .venv, installs MuJoCo 3.17 + NumPy, runs the tests (about 1 min)
source .venv/bin/activate
```

If ROS 2 is sourced in your shell (`/opt/ros/...` on `PYTHONPATH`), run `unset PYTHONPATH` before activating the
environment, and run tests with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests`; otherwise pytest tries to
load ROS's `launch_testing` plugin and fails. `setup.sh` and `run_all.sh` already do this.

No GPU, CUDA or JAX is needed: the physics runs on CPU threads through `mujoco.rollout` and the policy network is tiny.

## Run order

| Step | Command | What it does | Time on the 2-core build machine |
|---|---|---|---|
| 0 | `python scripts/benchmark.py 64 256 512` | Simulation speed on your machine | seconds |
| 1 | `python scripts/p1_single_drone.py` | One drone: hover power, endurance, step response, path tracking | 40 s |
| 2 | `python scripts/p2_pair.py` | Two drones + load: hover, commanded vs measured share, tracking, payload sweep | 45 s |
| 3 | `python scripts/p3_flight.py` | Full flights to low-battery landing, with and without wind | 40 s |
| 4 | `python scripts/tune_rules.py --n 128 --grid full` | Tunes the four rule-based managers | about 2 h there; much less on 12 threads |
| 5 | `python scripts/evaluate.py --quick` | Rules-only comparison -> `results/summary.md` | 17 min |
| 6 | `python scripts/train.py --mode residual_curv --seed 0` | PPO, 10 M manager steps (also `residual_volt`, `scratch`) | about 50 min per run at 3,500 steps/s |
| 7 | `python scripts/evaluate.py` then `python scripts/plots.py` | Full paired comparison, figures, verdict | - |
| - | `python scripts/view.py --manager volt_curv --kind aged_soc` | Watch one flight in the MuJoCo viewer | - |

`./run_all.sh` runs steps 0-7 in order. Training writes a checkpoint every five updates; rerun the same command to resume.
Use the step-0 benchmark to estimate your own training time (it prints hours per 10 M steps).

## What is checked (run on the build machine, 2026-12-06)

| Check | Result |
|---|---|
| Hover thrust and power, 47 g | 0.461 N, 11.0 W (matches the formula) |
| Hover endurance, stock 37 g drone | 9.4 min (datasheet: 10 min) |
| Hover endurance, 47 g drone | 6.4 min |
| 0.5 m position step | settles in 0.54 s, 3.9 % overshoot |
| Single-drone figure-eight at 0.8 m/s | 1.2 cm RMS |
| Pair hover, 30 g load | 0.05 cm RMS; recovers from a payload shove |
| Commanded share 0.3 / 0.5 / 0.7 | measured 0.302 / 0.500 / 0.698 from cable tensions |
| Pair figure-eight, 30 g | 1.7 cm RMS at 0.6 m/s, 4.3 cm at 0.8 m/s |
| Unit tests | 10 passed |

### Payload sweep (hover, equal share, new full packs)

| Load across both drones | Hover time to landing | Charge left | Thrust margin at 50 % charge |
|---|---|---|---|
| 30 g | 3.5 min | 16 % | 26 % |
| 40 g | 2.8 min | 23 % | 15 % |
| 50 g | 1.3 min | 59 % | 2 % |
| 60 g | 0.4 min | 85 % | - |

The nominal load is therefore **30 g** (`payload.mass`); training samples 20-40 g. Change it in the config if bench tests
show the packs sag less than assumed.

### First rule comparison (coarse tuning, 8 flights per scenario - rerun steps 4-5 for proper numbers)

Distance carried per charge, 30 g load, no wind:

| Manager | Matched packs | One pack at 70 % | One aged pack | Aged full + healthy 75 % |
|---|---|---|---|---|
| Equal share | 146 m | 91 m | 68 m | 68 m |
| Balance state of charge | 146 m | 107 m | 68 m | 40 m |
| Balance loaded voltage | 145 m | 105 m | 103 m | 84 m |
| Voltage + path-speed rule | 187 m | 140 m | 132 m | 103 m |

The 4 m/s wind wall lowers these by 1-15 %. Full tables: `results/summary.md`; figures: `results/*.png`.
No RL result exists yet: `results/sandbox_check/` holds only a 1 M-step run that confirms training runs end to end.

## Layout

```
config/default.yaml     every physical number, with ASSUMED flags
cfload/model.py         generates the MuJoCo models (also written to models/*.xml)
cfload/batchsim.py      N environments stepped together on CPU threads
cfload/battery.py       flight-pack voltage sag, charge, voltage-limited thrust, power
cfload/lowlevel.py      attitude control, motor mixing, thrust limits
cfload/formation.py     load share -> cable forces and directions
cfload/env.py           the two-drone environment (manager interface, supervisor, scenarios, rollout)
cfload/managers.py      equal share, SoC balancing, voltage balancing, voltage + path-speed
cfload/ppo.py           PPO in NumPy (scratch and residual policies)
cfload/single.py        one drone without cables (phase-1 checks)
scripts/                the steps above
tests/                  pytest checks for each phase
docs/                   build plan, literature notes, earlier prototype findings, STATUS.md
prototype/              the earlier NumPy point-mass simulation the code was ported from
HARDWARE_NOTES.md       bench tests and first flight experiment
```

## How the pieces work

- **Manager (10 Hz):** receives 19 numbers (both loaded voltages, thrust and headroom, path phase, speed, share, payload
  error, wind indicator, charge estimates) and returns a share target and a speed target.
- **Formation layer (125 Hz):** splits the cable force needed by the payload according to the share, turns that into drone
  position set-points, damps payload swing, and removes steady offsets from wind.
- **Flight controller (250 Hz):** thrust-vector tracking with a geometric attitude loop, motor mixing with torque priority,
  first-order rotor-speed lag, per-motor thrust cap that falls with pack voltage.
- **Battery:** `P = 0.5 W + sum 67.2 f^1.5`, current from `P = V I` with internal resistance, thrust cap proportional to V^2.
- **Supervisor:** lands the team when a filtered pack voltage is under 3.0 V or a drone has no thrust headroom; a flight
  counts as a crash if a drone or the payload gets too low, the drones come within 18 cm, or the payload is 0.5 m off its path.
- **Reward / tuning objective:** metres advanced along the path, minus a penalty when payload error exceeds 6 cm, minus 20 for a crash.

## Known limits

- Contacts are switched off (no take-off or landing dynamics); flights start in the air at equilibrium.
- The payload is a point mass (cables attach at its centre). No downwash on the payload, no rotor aerodynamics in cross-wind.
- The datasheet mass (37 g) and the Graefe et al. vehicle (44 g with guards) differ; weigh your drone.
- Motor numbering and spin directions in `cfload/model.py` should be checked against the firmware before hardware use.
