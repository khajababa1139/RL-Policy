# Status against the build plan (2026-12-06)

| Phase | State |
|---|---|
| P0 environment | Done: MuJoCo 3.17 (latest with Python 3.10 wheels), CPU only; tests also pass in a clean Python 3.10 environment |
| P1 single drone | Done, checks pass (`results/p1_single_drone.json`) |
| P2 pair + cables + payload | Done, checks pass (`results/p2_pair.json`) |
| P3 path, supervisor, wind | Done (`results/p3_flight.json`) |
| P4 rule managers | Code done; tuned on a coarse grid with 64 flights per candidate. Full grid still to run |
| P5 MJX port | **Not done - replaced** (see below) |
| P6 RL training | Code done and smoke-tested (1 M steps). The six 10 M-step runs are still to do |
| P7 evaluation | Code done; run so far only in quick mode, rules only |
| P8 hardware notes | `HARDWARE_NOTES.md` written |

## Deviations from the plan

1. **No MJX / GPU.** The plan allowed CPU MuJoCo with parallel execution as a fallback. It became the main path because
   `mujoco.rollout` steps all environments on CPU threads at about 130,000 physics steps/s on a 2-core machine, the policy
   is tiny, and GPU code could not be tested where this was built. An MJX port only makes sense if step 0 of the README
   shows training is too slow.
2. **250 Hz physics and attitude loop** (plan: 500 Hz). Tracking, push recovery and share accuracy were identical at
   both rates; 250 Hz is twice as fast and is the rate CrazyMARL uses. Set `sim.dt: 0.002`, `outer_div: 5`, `mgr_div: 50` to go back.
3. **Nominal load 30 g** (plan: 40 g with a fall-back rule). The 40 g case leaves 14.9 % thrust margin at half charge, under the plan's 15 % threshold.
4. **Training payload range 20-40 g** (plan: 30-60 g), because 50-60 g cannot be carried on one 350 mAh pack in this model.
5. **Package layout** `cfload/` + `scripts/` instead of `src/`; models are generated from the config.
6. Inertia (3.3, 3.6, 5.9)e-5 kg m^2 and torque coefficient 0.003 m now come from Graefe et al. (plan had placeholders).
7. An angular-acceleration feedback term was added to the attitude loop (as in the stock rate controller's D term) to get adequate damping with the 50 ms motor lag.
