# Build plan: energy-aware two-Crazyflie load carrying in MuJoCo

**Audience:** an AI coding agent (Claude Opus) working on Estyak's laptop, and any later chat that needs the full context.
**Owner:** Estyak Ahamed (BUET). **Written:** 2026-12-06.
**Read this whole file before writing code.** Sections 1-3 are fixed decisions. Sections 4-12 are the work, in order, each with an acceptance test. Do not skip acceptance tests.

---

## 1. What we are building and why

Two Crazyflie 2.1 Brushless drones carry one cable-suspended load around a lap inside a 4 x 3 x 2 m motion-capture volume. A slow "manager" decides how the load is split between the drones and how fast the team flies, using the drones' battery voltages. We compare rule-based managers against a learned (RL) manager.

**Research question:** does battery-aware load sharing extend the transport a team achieves per charge, and does an RL manager add anything over a simple rule?

**Gap this fills (from a read of ten papers, see `claude/literature-methods-and-gap.md` in the project):** no published multi-drone cable-transport method puts battery state into the policy's inputs, outputs or objective. All assume identical drones sharing equally. CrazyMARL (Lorentz et al., MuJoCo MJX) randomises the thrust limit so the policy tolerates discharge, and sends PWM without voltage compensation.

**Architecture (decided, laptop-only compute):**

```
manager (10 Hz)            rule OR RL policy -> [load share, path speed]
formation controller       cable-force allocation -> drone position set-points   (100 Hz)
drone controller           position PD + attitude control -> 4 motor thrusts      (500 Hz)
MuJoCo physics             rigid bodies, tendons as cables, motor lag             (500 Hz)
battery model              voltage sag, charge, voltage-limited thrust            (500 Hz)
```

RL sits only at the manager level. Motor-level RL (CrazyMARL style) is out of scope on this hardware; it is a stretch goal if HPC time appears.

**Earlier evidence (numpy prototype, `claude/sim-findings.md`):** with one drone battery each and a 40 g load, balancing loaded voltage gave up to +58 % distance per charge with one aged pack; adding a curvature-limited speed profile gave another 13-17 %; three RL variants did not beat that rule. Balancing state of charge was worse than equal sharing when pack resistance differed. Treat these as priors to re-test, not as results of this project. The configuration below (heavier 47 g drone, one 350 mAh flight pack) will change the numbers.

---

## 2. Fixed platform configuration

### 2.1 From the Bitcraze datasheet (Rev 3) and schematic (Rev G)

| Quantity | Value | Source |
|---|---|---|
| Take-off weight with propeller guards (one battery) | 37 g | datasheet, sec. 8 |
| Frame size, motor centre to motor centre (diagonal) | 100 mm | datasheet, sec. 8 |
| Motors | 4 x 08028, 10000 KV | datasheet, sec. 5 |
| Max thrust per motor | up to 30 g (0.294 N) | datasheet, sec. 5 |
| ESCs | 4 x 1-cell, 5 A, BLHeli_S / Bluejay | datasheet, sec. 5 |
| Propellers | 55 mm diameter, 35 mm pitch | datasheet, sec. 5 |
| Stock battery | 350 mAh 1-cell LiPo | datasheet, sec. 10 |
| Flight time, stock battery | 10 min | datasheet, sec. 5 |
| Max recommended payload | 40 g | datasheet, sec. 5 |
| Battery input | single 2-pin connector (P5), `+BATT` rail feeds all four ESCs directly | schematic p.1-2 |
| MCU | STM32F405 | datasheet, sec. 3 |

Derived: rotor arm length = 50 mm from centre; rotor positions at (+-35.4, +-35.4, 0) mm in an X layout.

### 2.2 Owner's instruction: two batteries per drone, one for flight, one for the marker

Each drone carries **two stock 350 mAh packs that are NOT connected to each other**. This is a fixed requirement; do not redesign it.

- **Flight pack:** one 350 mAh pack on the board's battery connector powers the drone (motors, ESCs, electronics). This is the only pack in the battery model.
- **Marker pack:** the second 350 mAh pack powers the motion-capture LED marker only. It has no electrical connection to the flight system. In simulation it is **dead mass** (plus the marker), nothing else. Its voltage is not an input to any manager.

| Quantity | Value | Status |
|---|---|---|
| Flight-pack capacity per drone | 350 mAh | one stock pack |
| Marker pack + LED marker + mount mass | 10 g | **ASSUMED - weigh it** (datasheet gives no battery mass) |
| Drone flying mass | 47 g | 37 + 10 |
| Onboard payload already used | 10 g of the 40 g recommended | |
| Remaining payload per drone | 30 g | 40 - 10 |
| **Suspended load budget across both drones** | **up to 60 g** | 2 x 30 |
| Nominal suspended load for experiments | 40 g (fall back to 30 g if P2 shows under 15 % thrust margin at mid charge) | sweep 30 / 40 / 50 / 60 g |
| Flight-pack resistance | single pack, R0 from 2.3 | |

Mounting: the marker pack and LED sit on top of the drone so the cameras see the LED. Model them as a point mass on the vertical axis about 15 mm above the board (adjust when measured); this raises the centre of gravity and adds inertia.

**Thrust and endurance check (model prediction with the assumed values in 2.3; P1 and P2 must reproduce or correct it):**

| Case (per drone) | Thrust needed | Electrical power | Pack current | Loaded voltage at 50 % charge | Notes |
|---|---|---|---|---|---|
| 37 g, no marker pack, no load | 0.36 N | 7.8 W | ~2.1 A | ~3.6 V | hover ~9.4 min to cut-off; datasheet says 10 min |
| 47 g, no load | 0.46 N | 11.0 W | ~3.0 A | ~3.5 V | hover ~6.3 min |
| 47 g + 15 g share (30 g load) | 0.61 N | 16.7 W | ~5 A | ~3.25 V | hover ~3.5 min, lands at ~16 % charge |
| 47 g + 20 g share (40 g load) | 0.67 N | 18.8 W | ~5.9 A | ~3.2 V | hover ~2.8 min, lands at ~23 % charge; thrust margin ~15 % |
| 47 g + 25 g share (50 g load) | 0.72 N | 21.0 W | ~6.5 A | below 3.1 V | hover ~1.6 min, lands at ~52 % charge |
| 47 g + 30 g share (60 g load) | 0.77 N | 23.4 W | ~7-8 A | below 3.0 V | hover ~0.5 min, lands at ~83 % charge; infeasible in this model |

"Thrust needed" includes the horizontal cable component (30 degree cable angle at 0.50 m separation). Real flight times will be shorter than ideal because the 3.0 V cut-off arrives before the pack is empty. With one 350 mAh pack at 5-8 A (14-23 C), voltage sag is large, so **battery effects will be strong in this configuration and the flights will be short (minutes).** Report the predicted flight time for each payload in P2 and send it to the owner before choosing the nominal load.

### 2.3 Parameters not in the datasheet (all go in one config file, each flagged `assumed: true`)

| Parameter | Start value | How to replace |
|---|---|---|
| Inertia of 47 g drone | Ixx = Iyy = 2.5e-5, Izz = 4.5e-5 kg m^2 | Take identified values from Graefe, Scherer, Hoenig, Trimpe, "How to Model Your Crazyflie Brushless" (arXiv 2603.05944) and its open-source repo, then add the marker pack and LED (10 g, ~15 mm above the board) by parallel-axis |
| Motor thrust lag | 0.05 s first order | same paper |
| Thrust-to-torque coefficient | 0.006 m | same paper (CrazyMARL used 0.006 for the brushed model) |
| Thrust vs command curve | linear in normalised command | same paper gives a polynomial |
| Max thrust vs voltage | f_max = 0.294 N x (V / 3.9 V)^2, capped at 0.294 | bench test: full throttle at several pack voltages |
| Electrical power | P = 0.5 W + sum over motors of 67.2 x f_i^1.5 (f in N) | fitted to 5 g/W near hover and the 10 min flight time; bench test with a power meter |
| Flight-pack resistance, new | 0.11 ohm (cell + connector + wiring) | bench test: voltage sag vs current |
| Flight-pack resistance, aged | 0.15 ohm | measure a worn pack |
| Open-circuit voltage curve | table below | standard 1S LiPo shape |
| Drone drag | F = -(0.008 + 0.003 |v|) v  (N, m/s) | wind-wall hover test |
| Payload drag | F = -(0.002 + 0.004 |v|) v | depends on payload shape |

OCV table (state of charge -> volts): 0: 3.30, 0.05: 3.60, 0.10: 3.68, 0.20: 3.73, 0.30: 3.77, 0.40: 3.80, 0.50: 3.84, 0.60: 3.87, 0.70: 3.92, 0.80: 3.98, 0.90: 4.08, 1.00: 4.20.

Resistance rises at low charge: R(z) = R0 x (1 + 0.8 exp(-z / 0.10)).

### 2.4 Scene

| Item | Value |
|---|---|
| Volume | x in [-2, 2], y in [-1.5, 1.5], z in [0, 2] m |
| Cable length | 0.50 m each |
| Horizontal drone separation | 0.50 m, formation axis fixed along world x |
| Payload reference path | figure-eight: x = 1.3 sin(th), y = 0.5 sin(2 th), z = 0.85 m (lap length 6.48 m, minimum radius 0.31 m) |
| Wind wall | jet blowing +y across the strip |x| < 0.5 m, smooth edges (0.12 m), speed 0-6 m/s, 15 % turbulence (Ornstein-Uhlenbeck, 0.25 s) - **geometry is assumed, ask the owner for the real outlet size and speed** |
| Low-battery landing | either drone's 1 s-filtered loaded voltage < 3.0 V, or filtered thrust headroom < 0.02 N |
| Crash | drone z < 0.3 m, payload z < 0.15 m, drone separation < 0.18 m, payload error > 0.5 m, or leaving the volume |

---

## 3. Rules for the agent

1. **Verify library facts against current documentation** (MuJoCo, MJX, Brax or MuJoCo Playground, JAX). Do not write API calls from memory; check that the feature exists in the installed version (especially MJX support for spatial tendons, tendon limits, sensors, and the chosen integrator).
2. **One config file** (`config/default.yaml`) holds every physical number. No magic numbers in code. Keep the `assumed` flags.
3. **Baselines get the same care as RL.** Tune rules on the same scenario distribution and the same objective the RL policy trains on.
4. **Paired evaluation.** Every method is evaluated on identical seeds and scenarios. Report paired differences with bootstrap 95 % intervals.
5. **Do not claim RL helps unless the interval excludes zero**, and say so plainly if it does not. A tie or a loss is a valid result.
6. **Label simulated results as simulated**, and list assumed parameters next to any headline number.
7. Stop and ask the owner when a decision is theirs: payload mass to use on hardware, wind-wall geometry, any change to section 2.
8. Commit after every phase. Save configs, seeds and git hash with every result file.
9. If something does not work, report what failed and what was tried. Do not hide a failed phase behind a later one.

---

## 4. Repository layout

```
cf-energy-load/
  config/default.yaml
  models/cf21bl.xml            single drone (two batteries)
  models/pair_payload.xml      two drones + payload + tendons
  src/
    params.py                  load config
    battery.py                 OCV, sag, charge, thrust cap, power
    wind.py                    jet + turbulence, drag forces
    path.py                    figure-eight, curvature, speed profile
    lowlevel.py                position + attitude control, motor mixing
    formation.py               cable-force allocation, share -> set-points
    supervisor.py              landing and crash logic
    env_cpu.py                 MuJoCo (CPU) environment, reference implementation
    env_mjx.py                 MJX (GPU) environment, same maths in JAX
    managers.py                equal / SoC / voltage / voltage+speed rules
    train_ppo.py
    evaluate.py
    plots.py
  tests/                       one test file per phase
  results/
  README.md
```

Write every controller and model function twice only if needed: prefer pure functions on arrays that run under both NumPy and JAX (`xp = np` or `jnp`).

---

## 5. Phases

### P0 - Environment (about 1 hour)

- Target machine: laptop with RTX 4050 (6 GB VRAM). Earlier notes say Ubuntu 24.04; **confirm OS and driver/CUDA versions first.**
- Python virtual environment; install MuJoCo, MJX, JAX with CUDA, and a PPO implementation that works with MJX (Brax PPO, or the trainer shipped with MuJoCo Playground - check which is current).
- **Accept:** a stock MJX example steps 1,024 environments on the GPU; `nvidia-smi` shows the process; JAX reports the GPU device.

### P1 - Single drone model (MuJoCo, CPU)

Build `models/cf21bl.xml`:

- One body with a free joint, explicit `<inertial>` (mass 0.047 kg, inertia from 2.3).
- Four rotor sites at (+-0.0354, +-0.0354, 0). Follow Bitcraze's motor numbering and spin directions from the firmware documentation.
- One actuator per rotor that applies force along body z at the rotor site plus a reaction torque about z (`gear` with a z-force of 1 and a z-torque of +-0.006, sign by spin direction). Control range 0 to 0.294 N.
- A simple collision geom (cylinder, radius about 0.075 m to cover the guards). A hook site just below the centre for the cable.
- Motor lag and the voltage-dependent cap are applied in code before writing `ctrl`: filter the commanded thrust with a 0.05 s first-order lag, then clip to f_max(V).

Skeleton (verify attributes against the docs):

```xml
<body name="cf0" pos="0 0 1">
  <freejoint/>
  <inertial pos="0 0 0" mass="0.047" diaginertia="2.5e-5 2.5e-5 4.5e-5"/>
  <geom type="cylinder" size="0.075 0.015" rgba=".2 .2 .2 1"/>
  <site name="cf0_hook" pos="0 0 -0.012"/>
  <site name="cf0_m1" pos=" 0.0354 -0.0354 0"/>
  <!-- m2..m4 -->
</body>
...
<actuator>
  <motor name="cf0_m1" site="cf0_m1" gear="0 0 1 0 0 -0.006" ctrlrange="0 0.294"/>
</actuator>
```

Implement `battery.py`:

```
P      = P0 + sum_i k_m * f_i^1.5              # W, f_i actual motor thrust
I      = (OCV - sqrt(OCV^2 - 4 R P)) / (2 R)   # A; if the root is negative -> brown-out
V      = OCV - I R
z     -= I dt / (3600 Q)                       # Q = 0.350 Ah, flight pack only
R      = R0 * (1 + 0.8 exp(-z/0.10))           # R0 = flight-pack resistance
f_max  = 0.294 * clip((V / 3.9)^2, 0, 1)
```

The marker pack is not modelled electrically; it only appears as mass in the MJCF.

Implement `lowlevel.py` for one drone: position PD with integral -> desired thrust vector -> geometric attitude controller (thrust direction + yaw, Lee/Mellinger style) -> body torques -> motor mixing. Run attitude control every physics step (500 Hz), position loop at 100 Hz.

**Accept:**
- Hover with 47 g uses 0.461 N total; logged electrical power within 3 % of the formula.
- Sanity check with the single-battery 37 g configuration: hover endurance to 3.0 V is 9-11 min (datasheet says 10).
- 47 g hover endurance (flight pack only, marker pack as dead mass) is reported to the 3.0 V cut-off (ideal-energy estimate about 7 min; state the simulated number).
- 0.5 m position step settles in under 1.5 s with under 10 % overshoot; figure-eight (no payload) at 0.8 m/s tracks within 3 cm RMS.

### P2 - Pair with cables and payload

Build `models/pair_payload.xml`: two drones, one payload body with a free joint (box, 8 cm, mass from config), and two **spatial tendons** from each drone hook site to a payload hook site, each `limited="true"` with `range="0 0.5"` so they pull only when taut. Tune the tendon limit softness (`solreflimit` / `solimplimit`) so stretch at hover is a few millimetres and the simulation is stable at the chosen time step. Start with time step 0.002 s; pick the integrator after checking stability and MJX support.

Cable tension is needed for validation and for reward terms. Try the tendon limit-force sensor first. If MJX does not expose it, compute tensions from the payload's dynamics: solve `m_L (a_L - g) - drag = T0 n0 + T1 n1` for (T0, T1) using the two cable directions.

Implement `formation.py` (this is the allocation that worked in the prototype):

```
F      = m_L (a_ref + g e3)                         # total cable force wanted on the payload
lam    = lam_table(s) * F_z                         # internal force giving 0.50 m separation
F0     = s F + lam e_x ;  F1 = (1 - s) F - lam e_x  # drone 0 sits on +x
u_i    = F_i / |F_i|                                # desired cable directions
iL    += ki_L (r - p_L) dt, clipped                 # slow integral on payload error
p_i*   = r + l u_i + iL - k_sw (v_L - v_ref)_xy     # swing damping
f_i*   = m_q (a_ref + g e3) + PD(p_i* - p_i) + integral + F_i   # thrust vector command
```

- `s` is drone 0's share of the vertical load, limited to [0.2, 0.8], rate-limited to 0.4 per second.
- `lam_table(s)` solves `l [ lam/sqrt(lam^2+s^2) + lam/sqrt(lam^2+(1-s)^2) ] = d` by bisection once at start-up.
- Prototype gains (retune for full attitude dynamics): drone loop 7 rad/s with damping 0.9; `k_sw = 0.2 s`; `ki_L = 0.5 1/s`; cable-direction filter 0.05 s.
- **Sign trap:** swing damping must move the formation *against* the payload's velocity error. Feeding payload position error through a lagging loop, or adding a force proportional to (v_L - v_drone), made the prototype oscillate.
- With an uneven share the two drones fly at different heights (the heavier-loaded one sits higher). That is expected.

**Accept:**
- Hover, s = 0.5: payload error under 1 cm RMS, no sustained swing after a 10 cm push.
- Commanded share 0.3 / 0.5 / 0.7 gives measured vertical tension share within +-0.03.
- Figure-eight at 0.8 m/s: payload error under 5 cm RMS. Record the speed at which tracking fails (prototype: about 1.1-1.2 m/s, limited by tilt in the tight turns).
- Repeat hover and the share test at 30, 40, 50, 60 g. For each, report thrust margin at full and at 50 % charge, and the hover flight time to the 3.0 V cut-off. Send this table to the owner before fixing the nominal load (default 40 g, fall back to 30 g if margin at 50 % charge is under 15 %).

### P3 - Path, supervisor, wind

- `path.py`: reference position, velocity, acceleration from path phase and commanded speed (speed slew limit 0.5 m/s^2); curvature; and a curvature-limited speed profile `v(th) = min(v_hi, sqrt(a_lat / kappa))` followed by backward and forward passes so speed changes stay within 0.4 m/s^2.
- `supervisor.py`: landing and crash rules from 2.4. Thrust headroom = f_max total minus commanded thrust magnitude, filtered at 0.5 s.
- `wind.py`: jet profile, per-body turbulence, drag applied as external force on each body (`xfrc_applied`).

**Accept:** a full flight to low-battery landing runs without crashes at s = 0.5, 0.9 m/s, 40 g, new packs, for wind 0 and 4 m/s. Log time, distance, final charge, tracking error.

### P4 - Rule-based managers and scenario sets

Manager interface: called at 10 Hz with an observation vector, returns `[share_target, speed_target]`.

Observation (also the RL input, 19 numbers):

| # | Content |
|---|---|
| 0-1 | filtered loaded voltage of each drone minus 3.0 V (add 10 mV noise) |
| 2-3 | mean thrust of each drone / max thrust |
| 4-5 | mean thrust headroom of each drone / max thrust |
| 6-9 | sin th, cos th, sin 2th, cos 2th (path phase) |
| 10 | current speed / 1.5 |
| 11 | current share, mapped to [-1, 1] |
| 12 | mean payload error / 0.1 m |
| 13-14 | cross-wind component of each drone's position integrator (wind indicator) |
| 15-16 | charge used so far by each drone's flight pack, from a nominal model (fraction of 350 mAh) |
| 17-18 | each drone's charge estimate from resting voltage before take-off |

Managers:

1. **Equal share**: s = 0.5, constant speed.
2. **Balance state of charge**: s = 0.5 + K (z0_est - z1_est), estimates from items 15-18.
3. **Balance loaded voltage**: s = 0.5 + K (V0 - V1). Prototype optimum K = 1.0 per volt; high gains (4+) drove the share to its limits and caused saturation.
4. **Voltage + path-speed**: rule 3 plus the curvature speed profile, scaled by `lo + (1 - lo) clip((V_min - 3.05) / knee, 0, 1)`. Prototype optimum: v_hi 1.3 m/s, a_lat 3.0 m/s^2, lo 0.8, knee 0.4 V.
5. **Best fixed setting in hindsight** (uses hidden truth; reference only): grid over constant share and speed per scenario.

Scenario sets:

- **Training / tuning distribution** (randomised per episode): each drone's initial flight-pack charge U(0.40, 1.0); flight-pack resistance U(0.09, 0.17) ohm; flight-pack capacity U(0.28, 0.36) Ah; payload U(30, 60) g (episodes that cannot take off end immediately with no penalty); wind 0 with probability 0.35 else U(1.0, 4.5) m/s; turbulence U(0.08, 0.22); random start phase.
- **Fixed test scenarios** (each at wind 0 and 4 m/s, payload 40 g, plus a 60 g repeat): matched new packs; one drone starts at 70 %; one drone with an aged flight pack (0.15 ohm, 0.31 Ah); aged-and-full versus healthy-at-75 %. Randomise which side the weaker drone flies on.

Objective for tuning and for RL (per 0.1 s manager step):

```
reward = metres advanced along the path
         - 0.4 * clip((mean payload error - 0.06) / 0.10, 0, 3) * 0.1
         - 20 if crash
```

Tune rules 1-4 by grid search on the training distribution (at least 128 paired episodes per candidate).

**Accept:** table of the five managers on all fixed scenarios (distance per charge, flight time, tracking error, fraction of flights ended by thrust limit, crash rate), and their scores on a held-out sample of the training distribution with paired intervals. **This table alone answers half the research question - send it to the owner before starting RL.** Note explicitly how the voltage-balancing gain compares with the prototype's (the prototype used a 40 g drone; here the drone is 47 g on the same single 350 mAh pack, so currents and sag are higher).

### P5 - Port to MJX and check parity

- Re-express the environment step in JAX: 50 physics steps per manager step, with battery, wind, low-level and formation control inside the jitted step. No Python branching on traced values; use `jnp.where` and `lax.scan`.
- Auto-reset finished environments with a fresh scenario.
- **Parity test:** same initial state and same manager actions in `env_cpu` and `env_mjx` for 10 s; payload position differs by under 1 cm, voltages by under 5 mV. Investigate before continuing if not.
- **Throughput benchmark:** environments in {256, 512, 1024, 2048, 4096}; record manager steps per second and VRAM. Choose the largest count that fits in about 5 GB. Use float32.
- If spatial tendons or their limits are not supported in the installed MJX, fall back in this order: (a) model each cable in code as a one-sided spring-damper applied through external forces (the prototype did this with stiffness 30 N/m, damping 1 N s/m at 100 Hz - stiffen for 500 Hz); (b) train on CPU MuJoCo with parallel processes. Tell the owner which path was taken.

**Accept:** parity passes; a benchmark table exists; the chosen environment count is written to the config.

### P6 - Train the RL manager

- **Policy form:** residual on rule 3 or rule 4.
  `share = clip(rule_share, 0.2, 0.8) + 0.2 tanh(a0)`, `speed = rule_speed * (1 + 0.3 tanh(a1))`.
  Train three variants: (A) from scratch (`share = 0.5 + 0.3 tanh(a0)`, `speed = 0.95 + 0.65 tanh(a1)`), (B) residual on voltage rule, (C) residual on voltage + path-speed rule.
- **Algorithm:** PPO, one centralised policy (the share is a team quantity). Actor MLP 2 x 64 tanh, critic 2 x 64, diagonal Gaussian with learned log-std starting near -0.7, observation normalisation.
- **Starting hyperparameters** (worked in the prototype at 5 Hz; adjust discount for 10 Hz): discount 0.9995, GAE 0.95, clip 0.2, learning rate 3e-4 decayed linearly, 5 epochs, gradient clip 0.5, reward scale 0.05, rollout about 12 s of flight per update.
- **Episodes:** start at random charge so cut-offs occur often. Loaded flights last only about 2-4 minutes (1,200-2,400 manager steps), so episodes can run to landing; keep a 300 s cap and bootstrap the value at the cap (truncation is not termination).
- **Budget:** at least 10 million manager steps per run, two seeds per variant. The prototype's curves flattened near 10 million. Derive wall-clock from the P5 benchmark and tell the owner before launching; run overnight if needed. Checkpoint every 10 minutes and make resume work.
- Log: mean return, distance, crash rate, action std, every 10 updates.

**Accept:** learning curves for six runs; each final policy saved with its normalisation statistics; a deterministic (mean-action) evaluation script loads them.

### P7 - Evaluate

- All managers and all RL policies on: the held-out training distribution (at least 160 paired episodes), every fixed scenario (at least 40 episodes each), a wind sweep 0 / 1.5 / 3 / 4.5 / 6 m/s on the aged-versus-healthy scenario, and the payload sweep 30 / 40 / 50 / 60 g.
- Robustness checks: resistance 0.19 ohm (outside training range), 20 mV voltage noise, 100 ms manager delay.
- Metrics: distance per charge, flight time, mean and 95th-percentile payload error, final charge of each drone, fraction ended by thrust limit, crash rate, energy drawn per metre.
- Statistics: paired difference versus the best rule, bootstrap 95 % interval.
- Figures: horizontal bars per scenario (rule-based one colour, learned another, wind result as a dot); wind sweep lines; one time trace of share, speed and both voltages for a mismatched flight; speed versus path phase for RL against the classical profile.

**Accept:** `results/summary.md` with the tables, the figures, and a verdict paragraph that follows rule 5 in section 3.

### P8 - Hand-over for hardware

Write `HARDWARE_NOTES.md`: which logged quantities the manager needs on the real system (battery voltage `pm.vbat`, motor commands, mocap pose of both drones and the payload), that the manager and formation layer can run on the ground computer and send position set-points at 50-100 Hz, the bench tests from 2.3 in priority order (pack sag first), and the first flight experiment (equal share versus voltage balancing with one part-charged drone, 40 g load).

---

## 6. Known pitfalls from the prototype

- A voltage-scheduled speed rule tuned on mixed charge levels was too fast at full charge and tripped the thrust-limit landing. Tune on the distribution but check the fixed scenarios.
- State-of-charge balancing can load the high-resistance pack and collapse its voltage. Keep it as a baseline; do not use it as the residual base.
- Thrust saturation pulls the drones together (horizontal thrust is sacrificed first). The headroom-based landing rule exists to turn that into a landing instead of a collision.
- Heavy payload plus low charge can be infeasible from the first second. Such episodes should end immediately as "cannot take off", with no crash penalty.
- Wind up to about 4.5 m/s cost only 1-5 % in the prototype because drag is small against thrust. The model had no rotor aerodynamics in cross-flow; real power may go either way.
- The flight pack runs at 5-8 A (14-23 C) with a 47 g drone and a load share, so sag is large and the 3.0 V cut-off arrives well before the pack is empty. Expect resistance mismatch to matter more than in the prototype, and expect the 50-60 g cases to be marginal or infeasible.
- The marker pack is dead mass only. Do not let any code path read its voltage or treat it as extra capacity.

---

## 7. Stretch goals (only after P7)

1. Decentralised version: each drone runs the same policy with its own and its teammate's voltage.
2. Formation heading relative to the wind as a third action.
3. Motor-level share-conditioned policy in the CrazyMARL framework (needs HPC: they used 16,384 environments and 2 billion steps).
4. Three drones.

---

## 8. Context to paste into a new chat

> Project: energy-aware load sharing for two Crazyflie 2.1 Brushless drones (propeller guards, 47 g assumed; one 350 mAh pack powers the drone, a second 350 mAh pack powers only the mocap LED marker and is dead mass in simulation) carrying a 30-60 g cable-suspended load (0.5 m cables) in a 4 x 3 x 2 m mocap pit with a wind wall. Simulation in MuJoCo / MJX on a laptop RTX 4050. A classical controller flies the drones; a 10 Hz manager sets load share and path speed from battery voltages. We compare equal share, SoC balancing, loaded-voltage balancing, voltage + curvature speed profile, and PPO policies (scratch and residual). Prior numpy prototype: voltage balancing gave large gains, RL did not beat the best rule, wind did not change rankings. Follow `BUILD_PLAN_mujoco_energy_aware_load_sharing.md` phase by phase; current phase: ____ ; last accepted test: ____ .
