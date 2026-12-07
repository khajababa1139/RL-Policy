# Literature: how the methods work, and where battery-aware load sharing fits

Date: 2026-12-06. Based on a full read of the ten uploaded papers. Companion to `sim-findings.md`.

## 1. Methods at a glance

| Paper | Type | Simulator | Policy input | Policy output | Low-level | Network / training | Hardware |
|---|---|---|---|---|---|---|---|
| CrazyMARL (Lorentz et al.) | End-to-end MARL | MuJoCo MJX + JaxMARL | Payload error and velocity, own position relative to payload, rotation matrix, velocity, body rates, previous action, teammates' positions relative to payload | 4 motor commands in [-1, 1], sent as PWM at 250 Hz | None | IPPO, shared parameters, no privileged critic. Actor 3x64 tanh, critic 3x128. 16,384 envs, 2e9 steps, one RTX 4000 Ada | 2 brushed Crazyflie 2.1, 10 g payload, policy onboard STM32F405 |
| Zeng et al., CoRL 2025 | Outer-loop MARL | Isaac Lab (Gazebo for ablations) | Load pose, goal relative to load, own state, one-hot ID, 3-frame history. No neighbour info | Reference acceleration + body rates at 100 Hz | INDI at 300 Hz, estimates cable force from accelerometer | MAPPO, centralised critic. MLP 1024-512-256-128, 17 h on RTX 3090 | Three 0.6 kg MAVs, 1.4 kg load, Raspberry Pi 5 onboard |
| Choi et al., RA-L 2026 (CBF) | Waypoint-level safe MARL | Custom 2D JAX model (point masses, virtual springs) | Own state, payload pose and velocity, goal, 8 nearest LiDAR returns, neighbours within 0.25 m | Planar acceleration at 10 Hz, integrated to a waypoint | Onboard PID, fixed altitude | DGPPO (learns a barrier function), GRU, 128 envs, 12 h | 3 to 6 Crazyflie 2.1 with thrust upgrade, 0.5 m cables, 27 g payload |
| CALM (Huo et al.) | MARL + estimators + feedforward | Isaac Lab | Own state, disturbance-observer outputs, payload-mass estimate, goal error and preview, 3-frame history | Acceleration, roll/pitch rates, 7 arm joints at 100 Hz | 300 Hz controller with observer correction | MAPPO, distributional critic that sees wind. MLP 1024-512-256-128, 2048 envs | Simulation only. Arms, not cables |
| Agarwal et al. (imitation) | Lightweight NN, not RL | Gazebo RotorS | Load pose, own pose and twist, cable attach points, 2 s reference; 3-step history | 2 s reference trajectory at 10 Hz | Flatness-based controller + INDI | TCN encoder + physics-informed decoder. DAgger, 20 rounds, 80 min on a laptop | Three 0.6 kg MAVs, 1.4 kg load |
| FLARE (Cao et al.) | Single-drone RL | Genesis | Drone and payload state, task targets | Collective thrust + body rates at 100 Hz | Rate controller | PPO, MLP 2x128 | One quadrotor |
| Learning to Throw (Zhai et al.) | Single-drone RL | Isaac Lab + PhysX, identified quadrotor model | Drone state, payload offset history, goal | Collective thrust + body rates + release, 50 Hz | Rate controller | PPO, asymmetric critic | 0.21 kg quadrotor, 85 g ball |
| Vazquez-Soqui et al. (SQP) | Model-based allocation | MATLAB/Simulink | - | Cable tensions and directions | 4-layer cascade | Minimises sum of squared tensions plus a cable-alignment penalty | Simulation only, 4 quadrotors |
| Foss et al. (rotating equilibrium) | Model-based, energy | - | - | Thrust vectors | LQR at 50 Hz | Formation spins so centrifugal force replaces horizontal thrust | Two 1.06 kg quadrotors, power measured in flight |
| Wahba et al. (kinodynamic planning) | Model-based planning | Dynobench, software-in-the-loop | - | Full-system trajectory | QP force-allocation geometric controller | Sampling-based geometric plan, then trajectory optimisation | Crazyflie 2.1 |

Simulator note: only CrazyMARL uses MuJoCo. Building on CrazyMARL makes MuJoCo MJX the natural choice, but it is not common to the field.

## 2. Three design patterns

1. **End-to-end motor control** (CrazyMARL). Small network, runs on the Crazyflie MCU, handles slack cables and ground starts. Load sharing is implicit: there is no "share" variable anywhere.
2. **RL on top of a classical inner loop** (Zeng, CBF, CALM). The policy outputs accelerations or waypoints; a model-based controller absorbs cable forces. Zeng et al. report that direct thrust commands failed to learn on their platform while acceleration commands transferred zero-shot.
3. **RL plus deterministic modules** (CALM). Observers, mass estimation and feedforward sit beside the policy and beat the same policy without them.

The lightweight non-RL option is imitation of a centralised planner (Agarwal): cheap to train, about twice the teacher's position error, no collision guarantee.

## 3. How each paper treats the battery

| Paper | Battery / energy treatment |
|---|---|
| CrazyMARL | PWM sent "without battery voltage compensation". Per-motor thrust cap randomised between 0.105 and 0.15 N so the policy is robust to discharge and motor ageing. "Energy" reward term only keeps actions away from saturation |
| Zeng et al. | One reward term penalises large total thrust |
| Learning to Throw | Simulator has an identified battery model with load-dependent sag, used for fidelity only |
| SQP | Claims balanced tensions give uniform battery discharge; no battery model, simulation only |
| Rotating equilibrium | Measures real power; assumes identical drones share equally "and therefore optimally"; hover only |
| Kinodynamic planning | Energy in Wh as a trajectory cost |
| CBF, CALM, FLARE, imitation | None |

**No paper puts battery state into the observation, the action or the objective, and every one assumes identical drones sharing equally.** Battery is either randomised away, modelled for realism, or asserted as a motivation.

## 4. Where the work can be introduced

Candidate contribution: **battery-aware load sharing for a two-Crazyflie cable-suspended payload, validated on hardware with deliberately mismatched packs.**

### Option A - classical only (simplest)
Voltage-balanced weights in a geometric / QP cable-force allocator (Wahba and Hönig style). `share = 0.5 + k (V1 - V2)`. Our own simulation: +58 % distance with one aged pack. Risk: seen as incremental without strong experiments.

### Option B - end-to-end battery-conditioned CrazyMARL
Add a battery model to MJX (thrust cap falls with loaded voltage, voltage falls with drawn power), add own and teammate voltage to the observation, reward time-to-first-cutoff. Cleanest "RL" story but hardest to learn (long horizon) and hardest to defend against Option A.

### Option C - share-conditioned RL policy + one-line voltage rule (recommended)
- Train a CrazyMARL-style policy that takes a **commanded load share** as an extra input and is rewarded for realising it (cable tensions are available in simulation), across the full range of thrust caps.
- At run time a one-line rule sets the share from the two loaded voltages.
- RL does what the papers show it is good at (slack-taut transitions, wind, operation near thrust limits); the energy logic stays a simple, explainable controller.
- Baselines: vanilla CrazyMARL (battery-blind), Option A, and Option B as an ablation ("can the policy learn the rule by itself?").

### Experiments that the literature does not have
- Two Brushless Crazyflies, one worn or part-charged pack; metric = flight time and distance to first low-battery landing.
- Voltage and motor command logs to show the share actually shifts.
- Wind wall as disturbance (CrazyMARL flew in 3.5 m/s wind), not as the source of novelty.
- Port from brushed 2.1 to 2.1 Brushless using the Gräfe et al. model. CrazyMARL's direct-PWM argument relies on brushed-motor behaviour, so thrust-vs-command must be re-identified.

### Open risks
- Size of the gain depends on real pack resistance: bench-measure first.
- CrazyMARL's 3-drone success is 60 % and 6 drones fail, so stay with two.
- Zeng et al. needed load pose from mocap; so will this (available in the pit).
