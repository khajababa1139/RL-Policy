"""GPU version of the delivery environment.

Physics: MuJoCo MJX (the same model as cfload/delivery.py, compiled by JAX for the GPU).
Everything around the physics - team decoder, battery belief filter, forecast, position and attitude control, battery,
wind, task logic, resets - is a line-by-line JAX port of cfload/team.py and cfload/delivery.py, so that one policy step
of all environments is ONE compiled call on the GPU with no Python in between.

The NumPy versions stay the reference: they are what the ground station runs and what evaluation uses.
tests/test_mjx.py checks that this file reproduces them.

    env = MjxDeliveryEnv(8192)            # same interface as cfload.delivery.DeliveryEnv, arrays come back as NumPy
    obs, rew, done, info = env.step(action)
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.45")      # leave GPU memory for PyTorch (the networks)
import types
import numpy as np
import mujoco
import jax
import jax.numpy as jnp
from mujoco import mjx
from . import params, model, lowlevel as ll
from .team import Team, N_ACT, N_OBS, N_GLOB, N_TOK, TOK_BATT, TOK_BELIEF, TOK_FORECAST, TOK_HIST, BATTERY_OBS
from .delivery import N_PRIV

G = 9.81
MASS_FIELDS = ("body_mass", "body_subtreemass", "body_inertia", "body_invweight0", "dof_invweight0", "dof_M0", "tendon_invweight0")
N_MASS = 16                      # payload mass levels across the training range (MJX needs the derived constants per level)
SOLVER_ITERS, LS_ITERS = 6, 8    # constraint solver budget on the GPU (two cables + one floor contact converge well inside it)


def on_gpu():
    return any(d.platform == "gpu" for d in jax.devices())


def _norm(x, axis=-1, keepdims=False):
    return jnp.sqrt((x * x).sum(axis, keepdims=keepdims))


def _bw(mask, ref):
    return mask.reshape(mask.shape + (1,) * (ref.ndim - 1))


def tree_where(mask, a, b):
    return jax.tree.map(lambda x, y: jnp.where(_bw(mask, x), x, y), a, b)


def build(cfg, n, battery_obs="forecast"):
    """Returns (sample, reset, step, observe, priv, levels): pure JAX functions for n environments."""
    assert battery_obs in BATTERY_OBS
    c = cfg; b = c["battery"]; dr = c["drone"]; t = c["team"]; bl = c["belief"]; tk = c["task"]; rw = c["reward"]
    sv = c["supervisor"]; ar = c["arena"]; lw = c["lowlevel"]; nz = c["noise"]; s = c["scenarios"]; wc = c["wind"]
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    # ------------------------------------------------------------------ model
    xml = model.delivery_xml(c)
    xml = xml[:xml.index("  <sensor>")] + "</mujoco>\n"            # the tension sensors are not available in MJX
    rad = c["payload"]["radius"]; levels = np.linspace(s["payload"][0], s["payload"][1], N_MASS)

    def cmodel(mL):
        m = mujoco.MjModel.from_xml_string(xml); bid = m.body("payload").id
        m.body_mass[bid] = mL; m.body_inertia[bid] = 0.4 * mL * rad ** 2
        mujoco.mj_setConst(m, mujoco.MjData(m))
        m.opt.iterations = SOLVER_ITERS; m.opt.ls_iterations = LS_ITERS
        return m
    m0 = cmodel(c["payload"]["mass"])
    mx = mjx.put_model(m0, impl="jax")
    per = [mjx.put_model(cmodel(v), impl="jax") for v in levels]
    stk = {f: jnp.stack([getattr(p, f) for p in per]) for f in MASS_FIELDS}
    d0 = mjx.make_data(m0, impl="jax")
    b_cf = [m0.body("cf0").id, m0.body("cf1").id]; b_pl = m0.body("payload").id; nbody = m0.nbody
    levels_j = f32(levels)

    def physics(d, mi, ctrl, xfrc):
        def one(d, i, u, x):
            return mjx.step(mx.replace(**{f: stk[f][i] for f in MASS_FIELDS}), d.replace(ctrl=u, xfrc_applied=x))
        return jax.vmap(one)(d, mi, ctrl, xfrc)

    # ------------------------------------------------------------------ constants
    mq = params.drone_mass(c); l = c["cable"]["length"]; hook = f32([0.0, 0.0, -dr["hook_z"]])
    bmin = np.deg2rad(t["beta_min_deg"]); bmax = np.deg2rad(t["beta_max_deg"]); b0 = np.deg2rad(t["beta_init_deg"])
    Tmax0 = 4 * dr["f_motor_max"]; zg = rad + tk["ground_eps"]
    dt = c["sim"]["dt"]; odiv = c["sim"]["outer_div"]; pdiv = c["sim"]["policy_div"]; dt_o = dt * odiv; dt_p = dt * pdiv
    assert pdiv % odiv == 0
    K = lw["delay_steps"][1] + 1; tilt_max = np.deg2rad(dr["tilt_max_deg"]); H = bl["hist_len"]
    gains = ll.Gains(c); kR, kw, ka, Jd = f32(gains.kR), f32(gains.kw), f32(gains.ka), f32(gains.J)
    Ainv = f32(ll.Mixer(c).Ainv)
    ocv_soc, ocv_v = f32(b["ocv_soc"]), f32(b["ocv_v"])
    vmax3 = f32([t["v_h_max"], t["v_h_max"], t["v_z_max"]]); abox = f32(t["anchor_box"])
    Hs = jnp.linspace(0.0, bl["t_grid_max"], 19); qn = 3600.0 * bl["q_nom_ah"]
    drag_d = dr["drag"]; drag_p = c["payload"]["drag"]

    # ------------------------------------------------------------------ battery (cfload/battery.py)
    ocv = lambda z: jnp.interp(z, ocv_soc, ocv_v)
    resistance = lambda z, r0: r0 * (1.0 + b["r_low_gain"] * jnp.exp(-jnp.maximum(z, 0.0) / b["r_low_scale"]))
    power = lambda f: c["power"]["p0"] + c["power"]["k_motor"] * (jnp.maximum(f, 0.0) ** 1.5).sum(-1)
    f_motor_max = lambda V: dr["f_motor_max"] * jnp.clip((V / dr["v_ref"]) ** 2, 0.0, 1.0)
    p_thrust = lambda T: c["power"]["p0"] + 0.5 * c["power"]["k_motor"] * jnp.maximum(T, 0.0) ** 1.5

    def load(z, P, r0):
        e = ocv(z); R = resistance(z, r0)
        I = (e - jnp.sqrt(jnp.maximum(e * e - 4.0 * R * P, 0.0))) / (2.0 * R)
        return I, e - I * R

    def loaded_voltage(z, P, r):
        e = ocv(z); disc = e * e - 4.0 * resistance(z, r) * P
        return jnp.where(disc > 0, 0.5 * (e + jnp.sqrt(jnp.maximum(disc, 0.0))), 0.5 * e)

    def forecast(z, r, T):
        Pw = p_thrust(T); zc = jnp.clip(z, 0.0, 1.0)
        I = Pw / jnp.maximum(loaded_voltage(zc, Pw, r), 2.5)
        out = [(4 * f_motor_max(loaded_voltage(jnp.clip(zc - I * Hh / qn, 0.0, 1.0), Pw, r)) - T) / Tmax0 for Hh in bl["horizons"]]
        zgr = jnp.clip(zc[..., None] - I[..., None] * Hs / qn, 0.0, 1.0)
        Vg = loaded_voltage(zgr, Pw[..., None], r[..., None])
        bad = (Vg < b["v_cut"]) | (4 * f_motor_max(Vg) < T[..., None] + sv["hr_min"]) | (zgr <= b["soc_min"])
        first = jnp.where(bad.any(-1), jnp.argmax(bad, -1), len(Hs) - 1)
        out.append(Hs[first] / 120.0)
        Tp = T + bl["peak_dT"]
        out.append((4 * f_motor_max(loaded_voltage(zc, p_thrust(Tp), r)) - Tp) / Tmax0)
        return jnp.stack(out, -1)

    # ------------------------------------------------------------------ low level (cfload/lowlevel.py)
    def quat_to_R(q):
        w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        return jnp.stack([jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                          jnp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                          jnp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)

    def attitude_control(R, w, wdot, f_des):
        b3 = R[..., :, 2]
        T = jnp.maximum((f_des * b3).sum(-1), 0.0)
        zd = f_des / (_norm(f_des, keepdims=True) + 1e-9)
        yd = jnp.cross(zd, f32([1.0, 0.0, 0.0])); yd = yd / (_norm(yd, keepdims=True) + 1e-9)
        xd = jnp.cross(yd, zd)
        Rd = jnp.stack([xd, yd, zd], -1)
        E = jnp.einsum("...ji,...jk->...ik", Rd, R) - jnp.einsum("...ji,...jk->...ik", R, Rd)
        eR = 0.5 * jnp.stack([E[..., 2, 1], E[..., 0, 2], E[..., 1, 0]], -1)
        return T, -kR * eR - kw * w - ka * wdot + jnp.cross(w, Jd * w)

    def mixer(T, tau, fmax):
        f = T[..., None] * Ainv[:, 0] + tau[..., 0:1] * Ainv[:, 1] + tau[..., 1:2] * Ainv[:, 2] + tau[..., 2:3] * Ainv[:, 3]
        f = f - jnp.maximum(f.max(-1, keepdims=True) - fmax[..., None], 0.0)
        f = f + jnp.maximum(-f.min(-1, keepdims=True), 0.0)
        return jnp.clip(f, 0.0, fmax[..., None])

    def limit_thrust(f, Tmax):
        fz = jnp.clip(f[..., 2], 0.05, Tmax)
        hlim = jnp.minimum(jnp.sqrt(jnp.maximum(Tmax ** 2 - fz ** 2, 0.0)), fz * np.tan(tilt_max))
        hn = _norm(f[..., :2]) + 1e-9
        sat = (f[..., 2] > Tmax) | (hn > hlim)
        return jnp.concatenate([f[..., :2] * jnp.minimum(1.0, hlim / hn)[..., None], fz[..., None]], -1), sat

    drag = lambda v, co: -(co[0] + co[1] * _norm(v, keepdims=True)) * v

    # ------------------------------------------------------------------ team (cfload/team.py)
    def dirs(a_ref, psi, beta):
        ez = jnp.stack([a_ref[:, 0], a_ref[:, 1], G + jnp.maximum(a_ref[:, 2], -5.0)], -1)
        ez = ez / _norm(ez, keepdims=True)
        ax = jnp.stack([jnp.cos(psi), jnp.sin(psi), jnp.zeros_like(psi)], -1)
        ex = ax - (ax * ez).sum(1, keepdims=True) * ez
        ex = ex / _norm(ex, keepdims=True)
        return jnp.stack([jnp.sin(beta[:, 0:1]) * ex + jnp.cos(beta[:, 0:1]) * ez,
                          -jnp.sin(beta[:, 1:2]) * ex + jnp.cos(beta[:, 1:2]) * ez], 1)

    def team_reset(p, pL, vbat):
        d = p[:, 0] - p[:, 1]
        psi = jnp.arctan2(d[:, 1], d[:, 0]); beta = jnp.full((n, 2), b0)
        r = pL.at[:, 2].add(-0.02); zero3 = jnp.zeros((n, 3))
        u = dirs(zero3, psi, beta)
        Tf = jnp.full((n, 2), 0.46); Pf = p_thrust(Tf); Tc = jnp.zeros((n, 2))
        bz = jnp.full((n, 2), bl["z0"]); br = jnp.full((n, 2), bl["r0"])
        hist = jnp.stack([jnp.broadcast_to((vbat - 3.5)[:, :, None], (n, 2, H)), jnp.broadcast_to((Pf / 20.0)[:, :, None], (n, 2, H))], 2)
        return dict(r=r, vr=zero3, a_ref=zero3, psi=psi, beta=beta, u=u, v_cmd=zero3, psid=jnp.zeros(n), beta_tgt=beta,
                    stop_count=jnp.zeros(n, jnp.int32), prev=jnp.zeros((n, N_ACT)), p_sp=r[:, None, :] + l * u + hook,
                    o=jnp.zeros((n, 2)), od=jnp.zeros((n, 2)), bz=bz, br=br,
                    bP=jnp.broadcast_to(f32([bl["sz0"] ** 2, 0.0, bl["sr0"] ** 2]), (n, 2, 3)),
                    Pf=Pf, Tf=Tf, tVf=vbat, Tc=Tc, hist=hist, hist_t=jnp.zeros(n), fc=forecast(bz, br, jnp.maximum(Tf, Tc)))

    def team_act(E, a_raw, grounded):
        a = jnp.tanh(a_raw)
        v = a[:, :3] * vmax3
        nh = _norm(v[:, :2]) + 1e-9
        v = jnp.concatenate([v[:, :2] * jnp.minimum(1.0, t["v_h_max"] / nh)[:, None], v[:, 2:]], 1)
        stop = a[:, 4] > 0.0
        return {**E, "v_cmd": v, "psid": a[:, 3] * t["psi_rate"], "beta_tgt": bmin + 0.5 * (a[:, 5:7] + 1.0) * (bmax - bmin),
                "stop_count": jnp.where(stop & grounded, E["stop_count"] + 1, 0), "prev": a}

    def team_advance(E, pL, vL, grounded):
        h = dt_o
        a_cmd = t["k_v"] * (E["v_cmd"] - E["vr"])
        nh = _norm(a_cmd[:, :2]) + 1e-9
        a_cmd = jnp.concatenate([a_cmd[:, :2] * jnp.minimum(1.0, t["a_h_max"] / nh)[:, None],
                                 jnp.clip(a_cmd[:, 2:], -t["a_v_max"], t["a_v_max"])], 1)
        a_ref = E["a_ref"] + (a_cmd - E["a_ref"]) * (h / (t["a_tau"] + h))
        vr = E["vr"] + a_ref * h
        rf = E["r"] + vr * h
        e = rf[:, :2] - pL[:, :2]; ne = _norm(e) + 1e-9
        rxy = jnp.where((ne > t["leash_xy"])[:, None], pL[:, :2] + e * (t["leash_xy"] / ne)[:, None], rf[:, :2])
        rz = jnp.clip(rf[:, 2], rad - t["leash_down"], pL[:, 2] + t["leash_up"])
        r = jnp.concatenate([jnp.clip(rxy, -abox[:2], abox[:2]), jnp.minimum(rz, abox[2])[:, None]], 1)
        vr = jnp.where(r != rf, (r - E["r"]) / h, vr)                 # leash / walls stop the point
        psi = E["psi"] + E["psid"] * h
        beta = E["beta"] + jnp.clip(E["beta_tgt"] - E["beta"], -t["beta_rate"] * h, t["beta_rate"] * h)
        u = dirs(a_ref, psi, beta)
        p_sp = r[:, None, :] + l * u + hook
        v_sp = vr[:, None, :] + jnp.clip(l * (u - E["u"]) / h, -1.0, 1.0)
        rel = (vL - v_sp.mean(1))[:, :2] - E["od"]
        odd = t["k_sw"] * rel - 2.0 * t["sw_leak"] * E["od"] - t["sw_leak"] ** 2 * E["o"]
        odd = jnp.where(grounded[:, None], -4.0 * E["od"] - 4.0 * E["o"], jnp.clip(odd, -t["sw_max"], t["sw_max"]))
        od = E["od"] + odd * h
        o = jnp.clip(E["o"] + od * h, -0.25, 0.25)
        pad = lambda x: jnp.concatenate([x, jnp.zeros((n, 1))], 1)
        p_sp = p_sp + pad(o)[:, None, :]
        lo = f32([-ar["x"] + 0.12, -ar["y"] + 0.12, t["drone_z_min"]]); hi = f32([ar["x"] - 0.12, ar["y"] - 0.12, ar["z"] - 0.12])
        p_sp = jnp.clip(p_sp, lo, hi)
        v_sp = v_sp + pad(od)[:, None, :]
        a_sp = jnp.broadcast_to((a_ref + pad(odd))[:, None, :], (n, 2, 3))
        return {**E, "a_ref": a_ref, "vr": vr, "r": r, "psi": psi, "beta": beta, "u": u, "p_sp": p_sp, "o": o, "od": od}, (p_sp, v_sp, a_sp)

    def team_filter(E, vbat, thrust, grounded):
        h = dt_p
        Pw = p_thrust(thrust)
        I = Pw / jnp.maximum(vbat, 2.5)
        z = E["bz"] - I * h / qn
        P00 = E["bP"][..., 0] + bl["q_z"] ** 2 * h; P01 = E["bP"][..., 1]; P11 = E["bP"][..., 2] + bl["q_r"] ** 2 * h
        zc = jnp.clip(z, 0.0, 1.0)
        ex = jnp.exp(-zc / b["r_low_scale"])
        k = 1.0 + b["r_low_gain"] * ex; dk = -(b["r_low_gain"] / b["r_low_scale"]) * ex
        hm = ocv(zc) - I * E["br"] * k
        H0 = (ocv(zc + 0.01) - ocv(zc - 0.01)) / 0.02 - I * E["br"] * dk; H1 = -I * k
        S = H0 * H0 * P00 + 2 * H0 * H1 * P01 + H1 * H1 * P11 + bl["r_v"] ** 2
        K0 = (P00 * H0 + P01 * H1) / S; K1 = (P01 * H0 + P11 * H1) / S
        y = vbat - hm
        bz = jnp.clip(z + K0 * y, 0.0, 1.05); br = jnp.clip(E["br"] + K1 * y, 0.03, 0.40)
        bP = jnp.stack([jnp.maximum(P00 - K0 * (H0 * P00 + H1 * P01), 1e-8), P01 - K0 * (H0 * P01 + H1 * P11),
                        jnp.maximum(P11 - K1 * (H0 * P01 + H1 * P11), 1e-8)], -1)
        a = h / (1.0 + h)
        Vf = E["tVf"] + (vbat - E["tVf"]) * a; Tf = E["Tf"] + (thrust - E["Tf"]) * a; Pf = E["Pf"] + (Pw - E["Pf"]) * a
        Tc = jnp.where(~grounded[:, None], jnp.where(E["Tc"] > 0, E["Tc"] + (thrust - E["Tc"]) * (h / (2.0 + h)), Tf), E["Tc"])
        fc = forecast(bz, br, jnp.maximum(Tf, Tc))
        ht = E["hist_t"] + h; roll = ht >= bl["hist_dt"]
        new0 = jnp.stack([Vf - 3.5, Pf / 20.0], 2)[..., None]
        hist = jnp.where(roll[:, None, None, None], jnp.concatenate([new0, E["hist"][..., :-1]], -1), E["hist"])
        return {**E, "bz": bz, "br": br, "bP": bP, "tVf": Vf, "Tf": Tf, "Pf": Pf, "Tc": Tc, "fc": fc, "hist": hist,
                "hist_t": jnp.where(roll, 0.0, ht)}

    def observe(E):
        pL, vL, goal = E["m_pL"], E["m_vL"], E["m_goal"]
        g = goal - pL[:, :2]
        glob = jnp.concatenate([
            (pL[:, 0] / ar["x"])[:, None], (pL[:, 1] / ar["y"])[:, None], pL[:, 2:3], vL / 1.5, E["m_grounded"][:, None].astype(jnp.float32),
            g / 2.0, (_norm(g) / 3.0)[:, None], (E["r"] - pL) / 0.3, E["vr"] / 1.5, E["m_armed"][:, None].astype(jnp.float32),
            jnp.minimum(E["stop_count"] / t["stop_hold"], 1.0)[:, None], E["prev"][:, :5],
            jnp.clip(g / 0.25, -1.0, 1.0), jnp.clip((goal - E["r"][:, :2]) / 0.25, -1.0, 1.0)], 1)
        sz = jnp.sqrt(E["bP"][..., 0]); sr = jnp.sqrt(E["bP"][..., 2])
        Tmax_now = 4 * f_motor_max(E["tVf"])
        e1 = lambda x: x[..., None]
        tok = jnp.concatenate([
            (E["m_p"] - pL[:, None, :]) / 0.5, E["m_v"] / 1.5, E["m_tilt"] / 0.5, e1(E["m_thrust"] / Tmax0), (E["p_sp"] - E["m_p"]) / 0.2,
            e1(2.0 * (E["beta"] - bmin) / (bmax - bmin) - 1.0), e1(E["prev"][:, 5:7]), e1(E["tVf"] - 3.5), e1((Tmax_now - E["Tf"]) / Tmax0),
            e1(E["bz"]), e1((E["br"] - 0.13) / 0.05), e1(sz * 5.0), e1(sr / 0.03), E["fc"], E["hist"][:, :, 0], E["hist"][:, :, 1]], -1)
        keep = np.ones(N_TOK, np.float32)
        if battery_obs == "none": keep[TOK_BATT:] = 0
        elif battery_obs == "voltage": keep[TOK_BELIEF:] = 0
        elif battery_obs == "history": keep[TOK_BELIEF:TOK_HIST] = 0
        elif battery_obs == "belief": keep[TOK_FORECAST:] = 0
        else: keep[TOK_HIST:] = 0
        return jnp.concatenate([glob, (tok * keep).reshape(n, 2 * N_TOK)], 1)

    def priv(E):
        g = jnp.stack([E["W"] / 5.0, E["xc"], E["hw"], E["ztop"] / 2.0, (E["mL"] - 0.03) / 0.01, E["wp"] / 6.0 - 1.0, E["delay"] / 4.0], 1)
        d = jnp.stack([E["soc"], (E["R0"] - 0.13) / 0.05, (E["Q"] - 0.32) / 0.05, (E["cap"] - 0.97) / 0.03], -1)
        return jnp.concatenate([g, d.reshape(n, 8)], 1)

    # ------------------------------------------------------------------ scenarios and reset (cfload/delivery.py)
    def sample(key):
        ks = iter(jax.random.split(key, 64))
        U = lambda lo, hi, shape=(n,): jax.random.uniform(next(ks), shape, minval=lo, maxval=hi)
        Q = U(*s["capacity_ah"], (n, 2)); R0 = U(*s["r0"], (n, 2)); z0 = U(*s["soc0"], (n, 2))
        mm = U(0, 1) < s["p_mismatch"]; j = jax.random.randint(next(ks), (n,), 0, 2)
        sel = mm[:, None] & (jnp.arange(2)[None, :] == j[:, None])
        R0 = jnp.where(sel, U(*s["r0_aged"], (n, 1)), R0); Q = jnp.where(sel, U(*s["capacity_aged_ah"], (n, 1)), Q)
        mi = jax.random.randint(next(ks), (n,), 0, N_MASS)
        W = jnp.where(U(0, 1) < s["p_no_wind"], 0.0, U(*s["wind"]))
        bx, by = tk["start_box"]
        A = jnp.stack([U(-bx, bx), U(-by, by)], 1)
        cross = U(0, 1) < s["p_cross"]
        A = A.at[:, 0].set(jnp.where(cross, jnp.where(U(0, 1) < 0.5, -1.0, 1.0) * U(0.8, bx), A[:, 0]))
        B = jnp.stack([-jnp.sign(A[:, 0]) * U(0.8, bx), U(-by, by)], 1)
        Bf = jnp.stack([U(-bx, bx), U(-by, by)], 1)
        for _ in range(10):
            near = _norm(Bf - A) < tk["min_leg"]
            Bf = jnp.where(near[:, None], jnp.stack([U(-bx, bx), U(-by, by)], 1), Bf)
        near = _norm(Bf - A) < tk["min_leg"]
        Bf = jnp.where(near[:, None], jnp.stack([-jnp.sign(A[:, 0] + 1e-9) * bx, -A[:, 1]], 1), Bf)
        return dict(Q=Q, R0=R0, z0=z0, cap=U(*s["cap_scale"], (n, 2)), tb=1.0 + U(-1, 1, (n, 2)) * nz["thrust_bias"], mi=mi, mL=levels_j[mi],
                    W=W, TI=U(*s["turb"]), xc=U(*wc["xc"]), hw=U(*wc["half_width"]), ztop=U(*wc["z_top"]),
                    wp=U(*lw["w_pos_range"]), zp=U(*lw["z_pos_range"]), ki=U(*lw["ki_range"]),
                    delay=jax.random.randint(next(ks), (n,), lw["delay_steps"][0], lw["delay_steps"][1] + 1),
                    A=A, B=jnp.where(cross[:, None], B, Bf), psi0=U(0, 2 * np.pi))

    def measure(E, V, T, key):
        k = jax.random.split(key, 6); N = jax.random.normal
        qp = E["d"].qpos; qv = E["d"].qvel
        p = qp[:, :14].reshape(n, 2, 7)[:, :, :3]; quat = qp[:, :14].reshape(n, 2, 7)[:, :, 3:]
        v = qv[:, :12].reshape(n, 2, 6)[:, :, :3]
        R = quat_to_R(quat)
        pLm = qp[:, 14:17] + nz["payload_pos"] * N(k[0], (n, 3))
        return {**E, "m_p": p + nz["pos"] * N(k[1], (n, 2, 3)), "m_v": v + nz["vel"] * N(k[2], (n, 2, 3)),
                "m_tilt": R[:, :, :2, 2] + nz["tilt"] * N(k[3], (n, 2, 2)), "m_thrust": T * E["tb"],
                "m_vbat": V + nz["vbat"] * N(k[4], (n, 2)), "m_pL": pLm, "m_vL": qv[:, 12:15] + nz["payload_vel"] * N(k[5], (n, 3)),
                "m_grounded": pLm[:, 2] < zg, "m_armed": E["armed"], "m_goal": E["goal"]}

    def reset(sc, key):
        A = sc["A"]; psi = sc["psi0"]
        pL = jnp.concatenate([A, jnp.full((n, 1), rad - 0.0006)], 1)
        ax = jnp.stack([jnp.cos(psi), jnp.sin(psi), jnp.zeros(n)], 1)
        base = pL + f32([0, 0, -0.02 + l * np.cos(b0) - dr["hook_z"]])
        p = jnp.stack([base + l * np.sin(b0) * ax, base - l * np.sin(b0) * ax], 1)
        q1 = f32([1.0, 0, 0, 0])
        qpos = jnp.concatenate([p[:, 0], jnp.broadcast_to(q1, (n, 4)), p[:, 1], jnp.broadcast_to(q1, (n, 4)), pL, jnp.broadcast_to(q1, (n, 4))], 1)
        d = jax.vmap(lambda q: d0.replace(qpos=q))(qpos)
        fm = jnp.full((n, 2, 4), mq * G / 4.0)
        _, V = load(sc["z0"], power(fm), sc["R0"])
        T = team_reset(p, pL, V)
        z3 = jnp.zeros((n, 2, 3))
        E = dict(sc, d=d, fm=fm, nu=jnp.sqrt(fm), fcmd=jnp.broadcast_to(f32([0.0, 0.0, mq * G]), (n, 2, 3)), w_prev=z3, wdot=z3, integ=z3,
                 soc=sc["z0"], Vt=V, Vf=V, energy=jnp.zeros((n, 2)), hr=4 * f_motor_max(V) * sc["cap"] - mq * G, turb=jnp.zeros((n, 3, 3)),
                 buf=jnp.concatenate([jnp.broadcast_to(T["p_sp"][:, None], (n, K, 2, 3)), jnp.zeros((n, K, 2, 6))], -1),
                 goal=sc["B"], start=A, trips=jnp.zeros(n, jnp.int32), armed=jnp.zeros(n, bool), dwell=jnp.zeros(n, jnp.int32),
                 g_prev=jnp.ones(n, bool), vz_prev=jnp.zeros(n), phi=-_norm(A - sc["B"]), gtime=jnp.ones(n), ko=jnp.zeros(n, jnp.int32),
                 sat_time=jnp.zeros(n), vmin=V.min(1), ret=jnp.zeros(n), t_air=jnp.zeros(n), **T)
        return measure(E, V, fm.sum(-1), key)

    # ------------------------------------------------------------------ one policy step
    def wind_at(E, pos, j):
        e = wc["edge"]
        sx = 0.5 * (jnp.tanh((pos[:, 0] - E["xc"] + E["hw"]) / e) - jnp.tanh((pos[:, 0] - E["xc"] - E["hw"]) / e))
        sh = sx * 0.5 * (1.0 - jnp.tanh((pos[:, 2] - E["ztop"]) / e))
        return (E["turb"][:, j] * sh[:, None]).at[:, 1].add(E["W"] * sh)

    def outer(E, kb, key):
        k1, k2 = jax.random.split(key)
        qp = E["d"].qpos; qv = E["d"].qvel
        p = qp[:, :14].reshape(n, 2, 7)[:, :, :3]; v = qv[:, :12].reshape(n, 2, 6)[:, :, :3]
        pLm = qp[:, 14:17] + nz["payload_pos"] * jax.random.normal(k1, (n, 3))
        vLm = qv[:, 12:15] + nz["payload_vel"] * jax.random.normal(k2, (n, 3))
        E, (p_sp, v_sp, a_sp) = team_advance(E, pLm, vLm, pLm[:, 2] < zg)
        kb = (kb + 1) % K
        buf = E["buf"].at[:, kb].set(jnp.concatenate([p_sp, v_sp, a_sp], -1))
        sel = buf[jnp.arange(n), (kb - E["delay"]) % K]
        ep = sel[:, :, :3] - p; ev = sel[:, :, 3:6] - v
        wp = E["wp"][:, None, None]; zp = E["zp"][:, None, None]
        lim = f32([lw["int_max_xy"], lw["int_max_xy"], lw["int_max_z"]])
        integ = jnp.clip(E["integ"] + E["ki"][:, None, None] * ep * dt_o, -lim, lim)
        f = mq * (wp ** 2 * ep + 2 * zp * wp * ev + sel[:, :, 6:]) + integ + f32([0.0, 0.0, mq * G])
        Tmax = 4 * f_motor_max(E["Vt"]) * E["cap"]
        hr = E["hr"] + (Tmax - _norm(f) - E["hr"]) * (dt_o / sv["tau_hr"])
        fcmd, sat = limit_thrust(f, Tmax)
        return {**E, "buf": buf, "integ": integ, "hr": hr, "fcmd": fcmd, "sat_time": E["sat_time"] + sat.any(1) * dt_o, "ko": E["ko"] + 1}, kb

    def inner(E, key):
        qp = E["d"].qpos; qv = E["d"].qvel
        p = qp[:, :14].reshape(n, 2, 7)[:, :, :3]; quat = qp[:, :14].reshape(n, 2, 7)[:, :, 3:]
        v = qv[:, :12].reshape(n, 2, 6)[:, :, :3]; w = qv[:, :12].reshape(n, 2, 6)[:, :, 3:]
        wdot = E["wdot"] + ((w - E["w_prev"]) / dt - E["wdot"]) * (dt / (gains.acc_tau + dt))
        fmax = f_motor_max(E["Vt"]) * E["cap"]
        T, tau = attitude_control(quat_to_R(quat), w, wdot, E["fcmd"])
        f4 = mixer(T, tau, fmax)
        nu = E["nu"] + (jnp.sqrt(f4) - E["nu"]) * (dt / dr["tau_motor"])
        fm = jnp.minimum(nu ** 2, fmax[:, :, None])
        P = power(fm)
        I, Vt = load(E["soc"], P, E["R0"])
        soc = E["soc"] - I * dt / (3600.0 * E["Q"])
        Vf = E["Vf"] + (Vt - E["Vf"]) * (dt / b["tau_v"])
        tau_t = wc["turb_tau"]; sig = (E["TI"] * E["W"])[:, None, None]
        turb = E["turb"] - E["turb"] * (dt / tau_t) + sig * np.sqrt(2 * dt / tau_t) * jax.random.normal(key, (n, 3, 3))
        E = {**E, "turb": turb}
        xfrc = jnp.zeros((n, nbody, 6))
        for j in range(2):
            xfrc = xfrc.at[:, b_cf[j], :3].set(drag(v[:, j] - wind_at(E, p[:, j], j), drag_d))
        xfrc = xfrc.at[:, b_pl, :3].set(drag(qv[:, 12:15] - wind_at(E, qp[:, 14:17], 2), drag_p))
        d = physics(E["d"], E["mi"], fm.reshape(n, 8), xfrc)
        return {**E, "d": d, "wdot": wdot, "w_prev": w, "nu": nu, "fm": fm, "Vt": Vt, "soc": soc, "Vf": Vf, "energy": E["energy"] + P * dt}

    def phi_fn(pL, goal):
        dh = _norm(pL[:, :2] - goal)
        return -(dh + 0.7 * jnp.clip(1.0 - dh / 0.3, 0.0, 1.0) * jnp.maximum(pL[:, 2] - rad, 0.0)), dh

    def step(S, a_raw, auto_reset=True):
        E = S["env"]; key, k_scan, k_meas, k_samp, k_reset = jax.random.split(S["key"], 5)
        prev_a = E["prev"]
        E = team_act(E, a_raw, E["m_grounded"])

        def body(carry, k):
            E, kb, Vs, Ts = carry
            k0, k1 = jax.random.split(k)
            E, kb = outer(E, kb, k0)
            for kk in jax.random.split(k1, odiv):
                E = inner(E, kk); Vs = Vs + E["Vt"]; Ts = Ts + E["fm"].sum(-1)
            return (E, kb, Vs, Ts), None
        (E, kb, Vs, Ts), _ = jax.lax.scan(body, (E, S["kb"], jnp.zeros((n, 2)), jnp.zeros((n, 2))), jax.random.split(k_scan, pdiv // odiv))
        E = measure(E, Vs / pdiv, Ts / pdiv, k_meas)
        E = team_filter(E, E["m_vbat"], E["m_thrust"], E["m_grounded"])
        qp = E["d"].qpos; qv = E["d"].qvel
        p = qp[:, :14].reshape(n, 2, 7)[:, :, :3]; pL = qp[:, 14:17]; vL = qv[:, 12:15]
        grounded = pL[:, 2] < zg
        gtime = jnp.where(grounded, E["gtime"] + dt_p, 0.0)
        t_air = E["t_air"] + (~grounded) * dt_p
        vmin = jnp.minimum(E["vmin"], E["Vf"].min(1))
        phi, dh = phi_fn(pL, E["goal"])
        rew = rw["progress"] * (phi - E["phi"])
        armed = E["armed"] | ((pL[:, 2] - rad) > tk["arm_height"])
        at_goal = grounded & armed & (dh < tk["goal_tol"]) & (_norm(vL) < tk["speed_tol"])
        dwell = jnp.where(at_goal, E["dwell"] + 1, 0)
        delivered = dwell >= tk["dwell_steps"]
        rew = rew + delivered * (rw["deliver"] + rw["deliver_acc"] * (1.0 - dh / tk["goal_tol"]))
        rew = rew - (grounded & ~E["g_prev"]) * rw["impact"] * jnp.maximum(-E["vz_prev"] - tk["touchdown_v"], 0.0)
        rew = rew - rw["drag"] * grounded * jnp.maximum(_norm(vL[:, :2]) - 0.05, 0.0) * dt_p - rw["time"] * dt_p
        rew = rew - rw["d_action"] * ((E["prev"] - prev_a) ** 2).sum(1)
        trips = E["trips"] + delivered
        goal = jnp.where(delivered[:, None], E["start"], E["goal"]); start = jnp.where(delivered[:, None], E["goal"], E["start"])
        armed = armed & ~delivered; dwell = jnp.where(delivered, 0, dwell)
        phi = jnp.where(delivered, phi_fn(pL, goal)[0], phi)
        tt = E["ko"] * dt_o
        lowV = (E["Vf"] < b["v_cut"]).any(1) | (E["soc"] < b["soc_min"]).any(1)
        nohr = (E["hr"] < sv["hr_min"]).any(1)
        batt = lowV | nohr
        sep = _norm(p[:, 0] - p[:, 1])
        out = (jnp.abs(p[:, :, 0]) > ar["x"]).any(1) | (jnp.abs(p[:, :, 1]) > ar["y"]).any(1) | (p[:, :, 2] > ar["z"]).any(1) \
            | (jnp.abs(pL[:, 0]) > ar["x"]) | (jnp.abs(pL[:, 1]) > ar["y"])
        crash = (p[:, :, 2] < sv["z_min"]).any(1) | (sep < sv["sep_min"]) | out | ~jnp.isfinite(qp).all(1) | ~jnp.isfinite(qv).all(1)
        settled = grounded & (gtime > 0.2)
        fail_air = batt & ~settled & ~crash
        safe_end = batt & settled & ~crash
        stopped = (E["stop_count"] >= t["stop_hold"]) & settled & ~crash & ~batt
        timeout = (tt >= c["sim"]["t_max"]) & ~crash & ~batt & ~stopped
        rew = rew - rw["crash"] * crash - rw["fail_airborne"] * fail_air
        done = crash | batt | stopped | timeout
        ret = E["ret"] + rew
        E = {**E, "gtime": gtime, "t_air": t_air, "vmin": vmin, "armed": armed, "dwell": dwell, "trips": trips, "goal": goal, "start": start,
             "phi": phi, "g_prev": grounded, "vz_prev": vL[:, 2], "ret": ret}
        info = dict(crash=crash, fail_air=fail_air, safe_end=safe_end, stopped=stopped, timeout=timeout, thrust_limit=nohr & ~crash,
                    trips=trips, t=tt, t_air=t_air, vmin=vmin, ret=ret, sat_time=E["sat_time"], soc=E["soc"], energy=E["energy"],
                    delivered=delivered, term_obs=observe(E), term_priv=priv(E))
        if auto_reset:
            E = tree_where(done, reset(sample(k_samp), k_reset), E)
        return dict(env=E, kb=kb, key=key), (observe(E), priv(E), rew, done, info, view(E))

    def view(E):       # what a scripted manager and the diagnostics read
        return dict(r=E["r"], fc=E["fc"], Vf=E["tVf"], beta=E["beta"], psi=E["psi"], bz=E["bz"], br=E["br"], goal=E["m_goal"], pL=E["m_pL"],
                    vL=E["m_vL"], grounded=E["m_grounded"], t=E["ko"] * dt_o, pL_true=E["d"].qpos[:, 14:17], p_true=E["d"].qpos[:, :14].reshape(n, 2, 7)[:, :, :3],
                    hr=E["hr"], Vbat=E["Vf"], soc=E["soc"], trips=E["trips"])

    return types.SimpleNamespace(sample=sample, reset=reset, step=step, observe=observe, priv=priv, view=view, levels=levels,
                                 dt_p=dt_p, bmin=bmin, bmax=bmax)


class _TeamView:
    """The part of cfload.team.Team that scripted managers read, filled from the GPU state."""
    encode = Team.encode

    def __init__(self, c, F):
        self.c = c; self.bmin = F.bmin; self.bmax = F.bmax


class MjxDeliveryEnv:
    """Same interface as cfload.delivery.DeliveryEnv (what training needs of it); the simulation runs on the GPU."""
    n_act = N_ACT; n_obs = N_OBS; n_priv = N_PRIV

    def __init__(self, n, seed=0, cfg=None, battery_obs="forecast", scenario=None, **_):
        self.c = cfg or params.load_delivery(); self.n = n
        self.F = F = build(self.c, n, battery_obs)
        self.dt_p = F.dt_p; self.pdiv = self.c["sim"]["policy_div"]
        self._step = jax.jit(F.step); self._step_noreset = jax.jit(lambda S, a: F.step(S, a, auto_reset=False))
        self._reset = jax.jit(lambda key: F.reset(F.sample(key), key))
        self._reset_sc = jax.jit(F.reset); self._obs = jax.jit(F.observe); self._priv = jax.jit(F.priv); self._view = jax.jit(F.view)
        self.team = _TeamView(self.c, F); self.m = {}; self.t = np.zeros(n)
        self.key = jax.random.PRNGKey(seed)
        self.reset_all(scenario)

    def _pull(self, v):
        v = {k: np.asarray(x) for k, x in v.items()}
        tm = self.team; tm.r, tm.fc, tm.Vf, tm.beta, tm.psi = v["r"], v["fc"], v["Vf"], v["beta"], v["psi"]
        self.m = dict(goal=v["goal"], pL=v["pL"], vL=v["vL"], grounded=v["grounded"]); self.t = v["t"]; self.v = v

    def reset_all(self, scenario=None):
        """Start every environment afresh. scenario: optional dict of NumPy arrays (as cfload.delivery.sample_delivery
        returns) to fly given missions instead of random ones; payload masses are rounded to the nearest level."""
        self.key, k1, k2 = jax.random.split(self.key, 3)
        if scenario is None:
            E = self._reset(k1)
        else:
            sc = {k: jnp.asarray(v, jnp.int32 if k == "delay" else jnp.float32) for k, v in scenario.items()}
            mi = np.abs(np.asarray(scenario["mL"])[:, None] - self.F.levels[None, :]).argmin(1)
            sc["mi"] = jnp.asarray(mi, jnp.int32); sc["mL"] = jnp.asarray(self.F.levels[mi], jnp.float32)
            E = self._reset_sc(sc, k1)
        self.S = dict(env=E, kb=jnp.zeros((), jnp.int32), key=k2); self._priv_np = None
        self._pull(self._view(E))

    def obs(self):
        return np.array(self._obs(self.S["env"]))

    def priv(self):
        return self._priv_np if self._priv_np is not None else np.array(self._priv(self.S["env"]))

    def step(self, a_raw, auto_reset=True):
        fn = self._step if auto_reset else self._step_noreset
        self.S, (o, pv, r, d, info, v) = fn(self.S, jnp.asarray(a_raw, jnp.float32))
        d = np.array(d); info = {k: np.asarray(x) for k, x in info.items()}
        if not info["timeout"].any():
            info.pop("term_obs"); info.pop("term_priv")
        self._priv_np = np.array(pv); self._pull(v)
        return np.array(o), np.array(r), d, info
