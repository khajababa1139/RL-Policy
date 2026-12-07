"""N copies of one MuJoCo model stepped together with mujoco.rollout (multi-threaded C++).

Each call advances every environment by one physics step with its own motor thrusts and external
forces, so the controllers can stay vectorised NumPy while the physics runs in parallel threads.
"""
import copy, inspect, os
import numpy as np
import mujoco
from mujoco import rollout

_STATE = int(mujoco.mjtState.mjSTATE_FULLPHYSICS)
_CTRL = int(mujoco.mjtState.mjSTATE_CTRL) | int(mujoco.mjtState.mjSTATE_XFRC_APPLIED)


class BatchSim:
    def __init__(self, xml, n, nthread=None, per_env_models=False):
        self.model = mujoco.MjModel.from_xml_string(xml)
        m = self.model
        self.n = n
        self.nq, self.nv, self.nu, self.nbody = m.nq, m.nv, m.nu, m.nbody
        self.nthread = int(nthread or min(n, os.cpu_count() or 1))
        self.datas = [mujoco.MjData(m) for _ in range(self.nthread)]
        self.per_env = per_env_models
        self.models = [copy.copy(m) for _ in range(n)] if per_env_models else [m] * n
        self.nstate = mujoco.mj_stateSize(m, _STATE)
        assert self.nstate == 1 + m.nq + m.nv + m.na
        assert mujoco.mj_stateSize(m, _CTRL) == m.nu + 6 * m.nbody
        self.state = np.zeros((n, self.nstate))
        self.state[:, 1:1 + m.nq] = m.qpos0
        self._control = np.zeros((n, 1, m.nu + 6 * m.nbody))
        self._out = np.zeros((n, 1, self.nstate))
        self.sensordata = np.zeros((n, 1, max(m.nsensordata, 1)))[:, :, :m.nsensordata]
        self._sens = np.zeros((n, 1, m.nsensordata))
        self._kw = dict(control_spec=_CTRL, nstep=1, skip_checks=True)
        if "persistent_pool" in inspect.signature(rollout.rollout).parameters:
            self._kw["persistent_pool"] = True

    # views into the state
    @property
    def qpos(self):
        return self.state[:, 1:1 + self.nq]

    @property
    def qvel(self):
        return self.state[:, 1 + self.nq:1 + self.nq + self.nv]

    def body_id(self, name):
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)

    def set_body_mass(self, idx, body, mass, inertia):
        """Per-environment mass of one body (needs per_env_models=True)."""
        assert self.per_env
        b = self.body_id(body)
        for k, i in enumerate(np.atleast_1d(idx)):
            mi = self.models[int(i)]
            mi.body_mass[b] = float(np.atleast_1d(mass)[k])
            mi.body_inertia[b] = np.atleast_2d(inertia)[k]
            mujoco.mj_setConst(mi, self.datas[0])

    def step(self, ctrl, xfrc=None):
        """ctrl (n, nu); xfrc (n, nbody, 6) world-frame force+torque on each body, or None."""
        self._control[:, 0, :self.nu] = ctrl
        if xfrc is not None:
            self._control[:, 0, self.nu:] = xfrc.reshape(self.n, -1)
        rollout.rollout(self.models, self.datas, self.state, self._control, state=self._out, sensordata=self._sens, **self._kw)
        self.state[:] = self._out[:, 0]
        self.sensordata = self._sens[:, 0]

    def to_data(self, i, data):
        """Copy environment i into an MjData (for rendering)."""
        mujoco.mj_setState(self.model, data, self.state[i], _STATE)
        mujoco.mj_forward(self.models[i], data)
