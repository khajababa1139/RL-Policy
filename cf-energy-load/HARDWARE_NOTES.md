# Notes for moving to the real drones

Nothing here has been tested on hardware.

## What the manager needs at run time
- Loaded battery voltage of each drone's **flight pack** (Crazyflie log variable `pm.vbat`), low-pass filtered at about 1 s.
- Motor commands of each drone (thrust headroom), or simply the thrust command sent by the position controller.
- Mocap pose of both drones and the payload.

The manager (10 Hz) and the formation layer (about 100 Hz) can run on the ground computer and send position set-points;
the drones keep their stock attitude controller. The marker pack is never read: it only powers the LED.

## Bench tests, in priority order
1. **Pack sag**: loaded voltage against current (or throttle) at several charge levels, for every flight pack you will fly.
   This sets `battery.r0`, `r0_aged` and the resistance rise at low charge. The whole result depends on it.
2. **Thrust against voltage**: full-throttle thrust at several pack voltages (`drone.v_ref`, the V^2 law).
3. **Power against thrust**: with a power meter (`power.p0`, `power.k_motor`).
4. **Mass**: weigh the drone with guards, marker pack, LED and mount (`drone.mass_airframe`, `marker_mass`).
   Graefe et al. report 44 g with guards for their vehicle; the datasheet says 37 g.
5. **Thrust against command** for the Brushless (the CrazyMARL direct-PWM argument was made for brushed motors).
6. Wind-wall outlet size and speed profile (`wind.*`).

## First flight experiment
Two drones, 30 g load, 0.5 m cables, slow lap (0.5 m/s). One flight pack part-charged (about 70 %).
Compare equal share with voltage balancing (`share = 0.5 + K (V0 - V1)`), three flights each, same packs recharged to the
same levels. Record flight time and distance to the first low-battery warning, both voltages, and motor commands.

## Checks before flying
- Motor numbering and spin directions in `cfload/model.py` against the firmware documentation.
- The uneven share makes the two drones fly at different heights (up to about 9 cm at a 30/70 split). Check mocap coverage.
- The simulated cables attach at the payload's centre of mass; a real payload hung below its hook will swing differently.
