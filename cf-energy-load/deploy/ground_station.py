"""Ground-station loop for the two real Crazyflie 2.1 Brushless drones.

STATUS: SKELETON, NEVER RUN ON HARDWARE.  Everything below `GroundStationCore` (deploy/core.py, which is the tested
part) is glue that has to be completed and checked in the pit: the motion-capture reader, the thrust estimate, the
firmware controller choice and its gains.  Read deploy/README.md first.  Fly with a safety pilot and a kill switch.

    python deploy/ground_station.py runs/full/best_policy.npz --uri0 radio://0/80/2M/E7E7E7E701 --uri1 radio://0/80/2M/E7E7E7E702
"""
import sys, os, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfload import params, battery
from deploy.core import GroundStationCore

RATE = 100.0                      # Hz, set-point stream to each drone
A = np.array([-1.4, 0.0]); B = np.array([1.4, 0.0])     # pick-up and set-down points in the pit frame (m)


class Mocap:
    """TODO: connect to the lab's motion-capture system.  poll() must return, in the pit frame used in the simulation
    (origin at the centre of the floor, z up, wind wall blowing along +y):
        p (2,3) drone positions, q (2,4) drone quaternions (x, y, z, w), pL (3,) payload position.
    The payload needs its own marker; the marker pack on each drone gives that drone's pose."""
    def poll(self):
        raise NotImplementedError("fill in for the lab's motion-capture system")


def thrust_estimate(cmd_fraction, vbat, cfg):
    """TODO (calibration): total thrust in newtons from the firmware's commanded thrust fraction and the pack voltage.
    Placeholder = fraction of the voltage-dependent ceiling used in the simulation.  Replace with a thrust-stand fit."""
    return cmd_fraction * 4.0 * battery.f_motor_max(vbat, cfg)


def tilt_from_quat(q):
    x, y, z, w = q
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x)])      # x, y components of the body z axis


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("policy"); ap.add_argument("--uri0", required=True); ap.add_argument("--uri1", required=True)
    a = ap.parse_args()
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.crazyflie.log import LogConfig
    cfg = params.load_delivery(); core = GroundStationCore(a.policy, cfg); mocap = Mocap()
    rad = cfg["payload"]["radius"]; ground_z = rad + cfg["task"]["ground_eps"]
    cflib.crtp.init_drivers()
    vbat = np.full(2, 3.9); cmd = np.full(2, 0.4)

    def on_log(k):
        def cb(ts, data, lc):
            vbat[k] = data["pm.vbat"]; cmd[k] = data["stabilizer.thrust"] / 65535.0     # check both names against the firmware
        return cb

    with SyncCrazyflie(a.uri0, cf=Crazyflie(rw_cache="./cache")) as s0, SyncCrazyflie(a.uri1, cf=Crazyflie(rw_cache="./cache")) as s1:
        cfs = [s0.cf, s1.cf]
        for k, cf in enumerate(cfs):
            cf.param.set_value("stabilizer.estimator", "2")      # Kalman filter, fed with the motion-capture pose
            cf.param.set_value("stabilizer.controller", "2")     # a controller that tracks position + velocity + acceleration (check for the Brushless)
            lc = LogConfig(name="batt", period_in_ms=40); lc.add_variable("pm.vbat", "float"); lc.add_variable("stabilizer.thrust", "float")
            cf.log.add_config(lc); lc.data_received_cb.add_callback(on_log(k)); lc.start()
        m = mocap.poll(); p_prev = m["p"].copy(); pL_prev = m["pL"].copy()
        v = np.zeros((2, 3)); vL = np.zeros(3)
        # TODO: take-off to the start positions (slack cables above A) with the firmware's high-level commander, then:
        core.reset(m["p"], m["pL"], vbat)
        goal, start = B.copy(), A.copy(); armed = False; dwell = 0; tick = 0; dt = 1.0 / RATE
        every = int(round(core.dt_policy * RATE)); t_next = time.time()
        while True:
            m = mocap.poll()
            for k, cf in enumerate(cfs):
                cf.extpos.send_extpose(*m["p"][k], *m["q"][k])
            v += 0.3 * ((m["p"] - p_prev) / dt - v); vL += 0.3 * ((m["pL"] - pL_prev) / dt - vL); p_prev = m["p"].copy(); pL_prev = m["pL"].copy()
            grounded = m["pL"][2] < ground_z
            if tick % every == 0:
                armed |= (m["pL"][2] - rad) > cfg["task"]["arm_height"]
                dh = np.linalg.norm(m["pL"][:2] - goal)
                dwell = dwell + 1 if (grounded and armed and dh < cfg["task"]["goal_tol"] and np.linalg.norm(vL) < cfg["task"]["speed_tol"]) else 0
                if dwell >= cfg["task"]["dwell_steps"]:          # delivered: the next leg goes back
                    goal, start = start, goal; armed = False; dwell = 0
                meas = dict(p=m["p"], v=v, tilt=np.stack([tilt_from_quat(q) for q in m["q"]]), thrust=thrust_estimate(cmd, vbat, cfg),
                            vbat=vbat.copy(), pL=m["pL"], vL=vL, grounded=grounded, armed=armed, goal=goal)
                action, dbg = core.policy_tick(meas)
                print(f"V {vbat.round(2)}  charge est {dbg['soc_est'].round(2)}  cable angles {dbg['cable_angle_deg'].round(0)}  margin {dbg['margin_10s'].round(2)}")
                if dbg["stop"] or vbat.min() < 3.1:
                    break
            p_sp, v_sp, a_sp = core.setpoint_tick(dt, m["pL"], vL, grounded)
            for k, cf in enumerate(cfs):
                cf.commander.send_full_state_setpoint(p_sp[k], v_sp[k], a_sp[k], [0, 0, 0, 1], 0, 0, 0)
            tick += 1; t_next += dt; time.sleep(max(0.0, t_next - time.time()))
        # TODO: land both drones with the firmware's high-level commander (payload is on the floor, cables slack)
        for cf in cfs:
            cf.commander.send_notify_setpoint_stop()


if __name__ == "__main__":
    main()
