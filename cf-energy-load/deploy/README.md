# From the trained policy to the two real drones

**Status: the code path up to the set-points is tested in simulation; nothing here has been run on hardware.**

## What runs where

| Where | What | File | Tested |
|---|---|---|---|
| Ground PC, every 80 ms | battery belief filter, thrust forecast, observation, the network, action decoding | `deploy/core.py` (uses `cfload/team.py`, `cfload/capnet.py`) | yes, in simulation (`deploy/sim_in_the_loop.py`, `tests/test_delivery.py`) |
| Ground PC, every 10 ms | position / velocity / acceleration set-point for each drone | `deploy/core.py` | yes, in simulation |
| Ground PC | motion capture in, radio out, take-off and landing | `deploy/ground_station.py` | **no: skeleton** |
| Each drone | stock firmware: state estimator fed with the motion-capture pose, position controller | firmware | not by this project |

The network is a NumPy file (`*_policy.npz`); PyTorch is not needed on the ground PC.
The policy never commands motors. It commands where the load should go, how the formation is turned, and one cable angle
per drone; `cfload/team.py` turns that into set-points. The same `Team` class produced every set-point during training.

## Check before the first flight

1. `python deploy/sim_in_the_loop.py runs/full/best_policy.npz --kind aged --wind 3` must end with `OK`.
2. **Position controller.** The simulation assumes each drone tracks position, velocity and acceleration set-points with a
   second-order response (natural frequency 4.5 to 7 rad/s, damping 0.8 to 1.1, integrator 2 to 4 N/(m s), 8 to 32 ms delay;
   `config/delivery.yaml`, `lowlevel`). Fly one drone without load, log a 0.3 m step, fit the response, and widen the ranges
   if the real response falls outside them. The firmware controller must use the velocity and acceleration set-points
   (the swing damping depends on it); which controller does that well on the Brushless has to be established in the pit.
3. **Thrust estimate.** The belief filter needs each drone's thrust in newtons (±8 % is covered by training). Replace
   `thrust_estimate()` with a thrust-stand fit of commanded thrust and voltage.
4. **Battery model.** Log voltage and thrust for one hover-to-empty flight per pack and fit: open-circuit voltage curve,
   resistance, capacity, cut-off behaviour, thrust ceiling against voltage. Put the numbers in `config/default.yaml`
   (`battery`, `drone.f_motor_max`, `drone.v_ref`, `power`) and retrain; until then every simulated result rests on assumed values.
5. **Voltage reading.** `pm.vbat` must be the flight pack. The marker pack is never read.
6. **Payload marker.** The policy and the swing damping need the payload position at the set-point rate.
7. **Pit frame.** Origin at the centre of the floor, z up, the wind wall blowing along +y, jet centred near x = 0.

## Order of flights

One drone, no load, set-points from `core.setpoint_tick` with a scripted action (hover, slow moves) → two drones, no load →
two drones with the load and the classical manager (`cfload/scripted.py`, same interface) → the learned policy.
The classical manager through the same interface is the fallback and the comparison on hardware.
