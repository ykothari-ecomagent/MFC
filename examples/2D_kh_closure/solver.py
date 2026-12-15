#!/usr/bin/env python3
"""A differentiable copy of MFC's step for the viscous Kelvin-Helmholtz case (case.py --riemann hllc --Re ...), in PyTorch.

It reproduces, operation for operation, what MFC's simulation does for this case's options (check_solver.py compares the two):
the 5-equation model with two ideal gases of one gamma, WENO5-JS on the primitive variables, HLLC with direct wave speeds,
the face-difference viscous stress, SSP-RK3 and the adaptive CFL time step, on a periodic uniform grid of N x N cells over
[0, 1]^2 (N a power of two, so every grid quantity is exact). The source of each piece, in src/:
  conversion           common/m_variables_conversion.fpp (s_convert_conservative_to_primitive_variables), common/m_eos.fpp
  WENO5                simulation/m_weno.fpp (the weno_order = 5 loop; coefficients from s_compute_weno_coefficients)
  HLLC                 simulation/m_riemann_solver_hllc.fpp (the 5-equation, non-hypoelastic kernel)
  viscous stress       simulation/m_viscous.fpp (s_get_viscous, weno_Re_flux = F), simulation/m_riemann_state.fpp
                       (s_compute_cartesian_viscous_source_flux, s_calculate_shear_stress_tensor)
  RHS assembly         simulation/m_rhs.fpp (s_compute_directional_rhs, s_compute_additional_physics_rhs)
  time step            simulation/m_time_steppers.fpp (s_tvd_rk, s_compute_dt), simulation/m_sim_helpers.fpp
MFC's build may fuse multiply-adds, so agreement is to roundoff, not bit for bit.

State layout: q[..., var, y, x] with the conserved variables of restart_data/lustre_*.dat in MFC's order: alpha_rho_1,
alpha_rho_2, rho u, rho v, E, alpha_1, alpha_2. Any leading dimensions are a batch.
"""

import torch

NVAR = 7
GAMMA = 1.5  # fluid_pp(i)%gamma: MFC's 1/(gamma - 1), the same for both fluids
RE = 1e4  # fluid_pp(i)%Re(1), both fluids (case.py --Re 1e4)
SGM_EPS = 1e-16  # common/m_constants.fpp
WENO_EPS = 1e-10
CFL = 0.2
VISC_CAP = 0.61  # visc_dt_cap for 2-D face-difference viscosity (m_global_parameters.fpp)
X, Y = -1, -2  # axes of x and y in q[..., var, y, x]


def _weno_coefficients():
    """poly_coef_cb{R,L}(c, s, i) and d_cb{R,L}(s, c) of m_weno.fpp for one cell; on a power-of-two grid every face position is
    exact, so these are the same in every cell (h cancels exactly) and s_cb(i) can be taken as i."""

    def s(i):
        return float(i)

    cbR = [
        [((s(0) - s(1)) * (s(1) - s(2))) / ((s(0) - s(3)) * (s(3) - s(1))), ((s(0) - s(2)) + (s(1) - s(3))) / ((s(0) - s(2)) * (s(0) - s(3))) * (s(0) - s(1))],
        [((s(-1) - s(1)) * (s(1) - s(0))) / ((s(-1) - s(2)) * (s(2) - s(0))), ((s(0) - s(1)) * (s(1) - s(2))) / ((s(-1) - s(1)) * (s(-1) - s(2)))],
        [((s(-2) - s(1)) + (s(-1) - s(1))) / ((s(-1) - s(1)) * (s(1) - s(-2))) * (s(1) - s(0)), ((s(0) - s(1)) * (s(1) - s(-1))) / ((s(-2) - s(0)) * (s(-2) - s(1)))],
    ]
    cbL = [
        [((s(1) - s(0)) * (s(0) - s(2))) / ((s(0) - s(3)) * (s(3) - s(1))), ((s(0) - s(2)) + (s(0) - s(3))) / ((s(0) - s(2)) * (s(0) - s(3))) * (s(1) - s(0))],
        [((s(0) - s(-1)) * (s(0) - s(1))) / ((s(-1) - s(2)) * (s(0) - s(2))), ((s(1) - s(0)) * (s(0) - s(2))) / ((s(-1) - s(1)) * (s(-1) - s(2)))],
        [((s(-2) - s(0)) + (s(-1) - s(1))) / ((s(-2) - s(1)) * (s(1) - s(-1))) * (s(0) - s(1)), ((s(-1) - s(0)) * (s(0) - s(1))) / ((s(-2) - s(0)) * (s(-2) - s(1)))],
    ]
    dR = [((s(-2) - s(1)) * (s(1) - s(-1))) / ((s(-2) - s(3)) * (s(3) - s(-1))), 0.0, ((s(1) - s(2)) * (s(1) - s(3))) / ((s(-2) - s(2)) * (s(-2) - s(3)))]
    dL = [((s(-2) - s(0)) * (s(0) - s(-1))) / ((s(-2) - s(3)) * (s(3) - s(-1))), 0.0, ((s(0) - s(2)) * (s(0) - s(3))) / ((s(-2) - s(2)) * (s(-2) - s(3)))]
    dR[1] = 1.0 - dR[0] - dR[2]
    dL[1] = 1.0 - dL[0] - dL[2]
    return (cbR, dR), (cbL, dL)


WENO_R, WENO_L = _weno_coefficients()


def spacing(q):
    """Cell width of the N x N grid on [0, 1]^2 (pre_process/m_grid.f90): exact for N a power of two."""
    n = q.shape[X]
    assert q.shape[Y] == n and n & (n - 1) == 0, "solver.py assumes an N x N grid with N a power of two"
    return 1.0 / n


def to_primitive(q):
    """(alpha_rho_1, alpha_rho_2, u, v, p, alpha_1, alpha_2), as s_convert_conservative_to_primitive_variables."""
    ar1, ar2, ru, rv, E, a1, a2 = q.unbind(-3)
    rho = torch.clamp(ar1 + ar2, min=SGM_EPS)
    u, v = ru / rho, rv / rho
    dyn = (0.5 * ru) * u + (0.5 * rv) * v
    gamma = a1 * GAMMA + a2 * GAMMA
    return torch.stack([ar1, ar2, u, v, (E - dyn) / gamma, a1, a2], -3)


def sound_speed(p, rho, gamma):
    """s_compute_speed_of_sound: sqrt of the bulk modulus over rho, 1e-14 where that is negative (mixture_err)."""
    c2 = (((gamma + 1.0) * p) / gamma) / rho
    return torch.where(c2 < 0.0, torch.full_like(c2, 100.0 * SGM_EPS), torch.sqrt(torch.clamp(c2, min=0.0)))


def reynolds(a1, a2):
    """s_compute_interface_reynolds: the shear Reynolds number of the mixture."""
    return 1.0 / torch.clamp(a2 / RE + a1 / RE, min=SGM_EPS)


def weno(v, axis):
    """Each cell's WENO5-JS values at its right and left faces along axis (m_weno.fpp's vR_rs_vf and vL_rs_vf)."""
    vm2, vm1, vp1, vp2 = (torch.roll(v, k, axis) for k in (2, 1, -1, -2))
    d1, d0, dm1, dm2 = vp2 - vp1, vp1 - v, v - vm1, vm1 - vm2
    b = (
        13.0 / 12.0 * ((d1 - d0) * (d1 - d0)) + 0.25 * ((d1 - 3.0 * d0) * (d1 - 3.0 * d0)) + WENO_EPS,
        13.0 / 12.0 * ((d0 - dm1) * (d0 - dm1)) + 0.25 * ((d0 + dm1) * (d0 + dm1)) + WENO_EPS,
        13.0 / 12.0 * ((dm1 - dm2) * (dm1 - dm2)) + 0.25 * ((3.0 * dm1 - dm2) * (3.0 * dm1 - dm2)) + WENO_EPS,
    )
    out = []
    for cb, d in (WENO_R, WENO_L):
        poly = (v + cb[0][0] * d1 + cb[0][1] * d0, v + cb[1][0] * d0 + cb[1][1] * dm1, v + cb[2][0] * dm1 + cb[2][1] * dm2)
        a = [d[s] / (b[s] * b[s]) for s in range(3)]
        total = a[0] + a[1] + a[2]
        w = [a[s] / total for s in range(3)]
        out.append(w[0] * poly[0] + w[1] * poly[1] + w[2] * poly[2])
    return out  # right-face value, left-face value


def hllc(L, R, nrm):
    """HLLC flux at each face from its left and right primitive states (m_riemann_solver_hllc.fpp, wave_speeds = 1), the face
    velocity (normal: the contact speed; tangential: the L/R mean) and the face Reynolds number. nrm is 2 (u) or 3 (v)."""
    tan = 5 - nrm
    side = []
    for S in (L, R):
        ar1, ar2, u, v, p, a1, a2 = S.unbind(-3)
        rho = ar1 + ar2
        gamma = a1 * GAMMA + a2 * GAMMA
        E = gamma * p + (0.5 * rho) * (u * u + v * v)
        side.append(dict(S=S, rho=rho, p=p, E=E, c=sound_speed(p, rho, gamma), Re=reynolds(a1, a2), un=S[..., nrm, :, :], ut=S[..., tan, :, :]))
    l, r = side
    re_avg = 2.0 / (1.0 / l["Re"] + 1.0 / r["Re"])
    s_L = torch.minimum(l["un"] - l["c"], r["un"] - r["c"])
    s_R = torch.maximum(r["un"] + r["c"], l["un"] + l["c"])
    s_S = (r["p"] - l["p"] + l["rho"] * l["un"] * (s_L - l["un"]) - r["rho"] * r["un"] * (s_R - r["un"])) / (l["rho"] * (s_L - l["un"]) - r["rho"] * (s_R - r["un"]))
    s_M, s_P = torch.clamp(s_L, max=0.0), torch.clamp(s_R, min=0.0)
    den_L, den_R = torch.clamp(s_L - s_S, max=-SGM_EPS), torch.clamp(s_R - s_S, min=SGM_EPS)
    xi_L, xi_R = (s_L - l["un"]) / den_L, (s_R - r["un"]) / den_R
    xi_L_m1, xi_R_m1 = (s_S - l["un"]) / den_L, (s_S - r["un"]) / den_R
    half = torch.copysign(torch.full_like(s_S, 0.5), s_S)
    xi_M, xi_P = 0.5 + half, 0.5 - half
    adv_L, adv_R = l["un"] + s_M * xi_L_m1, r["un"] + s_P * xi_R_m1

    def upwind(i):  # partial densities and volume fractions
        return xi_M * L[..., i, :, :] * adv_L + xi_P * R[..., i, :, :] * adv_R

    def momentum(k):
        normal = k == nrm
        wave_L = s_L if normal else l["S"][..., k, :, :]
        wave_R = s_R if normal else r["S"][..., k, :, :]
        mL = l["rho"] * (l["un"] * L[..., k, :, :] + s_M * wave_L * xi_L_m1)
        mR = r["rho"] * (r["un"] * R[..., k, :, :] + s_P * wave_R * xi_R_m1)
        return xi_M * (mL + l["p"] if normal else mL) + xi_P * (mR + r["p"] if normal else mR)

    energy = xi_M * (l["un"] * (l["E"] + l["p"]) + s_M * (l["E"] * xi_L_m1 + xi_L * (s_S - l["un"]) * (l["rho"] * s_S + l["p"] / (s_L - l["un"])))) + xi_P * (
        r["un"] * (r["E"] + r["p"]) + s_P * (r["E"] * xi_R_m1 + xi_R * (s_S - r["un"]) * (r["rho"] * s_S + r["p"] / (s_R - r["un"])))
    )
    flux = torch.stack([upwind(0), upwind(1), momentum(2), momentum(3), energy, upwind(5), upwind(6)], -3)
    vel_normal = xi_M * adv_L + xi_P * adv_R
    vel_tangent = 0.5 * (l["ut"] + r["ut"])
    return flux, vel_normal, vel_tangent, re_avg


def viscous_flux(P, axis, vel_normal, vel_tangent, re_avg, h):
    """-tau on the faces normal to axis and -u.tau for the energy (s_compute_cartesian_viscous_source_flux), from compact face
    differences of the cell-centre velocity and 4-point averages of the one-sided differences across (m_viscous.fpp)."""
    other = Y if axis == X else X
    u, v = P[..., 2, :, :], P[..., 3, :, :]

    def normal_diff(f):  # (f[i+1] - f[i]) / h on face i+1/2
        return (torch.roll(f, -1, axis) - f) / h

    def tangential_diff(f):  # 0.25*(((dL(i+1) + dR(i+1)) + dL(i)) + dR(i)), dL/dR the backward/forward differences across
        dL, dR = (f - torch.roll(f, 1, other)) / h, (torch.roll(f, -1, other) - f) / h
        return 0.25 * (torch.roll(dL, -1, axis) + torch.roll(dR, -1, axis) + dL + dR)

    if axis == X:
        g11, g21, g12, g22 = normal_diff(u), normal_diff(v), tangential_diff(u), tangential_diff(v)
        vs_u, vs_v = vel_normal, vel_tangent
    else:
        g12, g22, g11, g21 = normal_diff(u), normal_diff(v), tangential_diff(u), tangential_diff(v)
        vs_u, vs_v = vel_tangent, vel_normal
    div = g11 + g22
    if axis == X:
        tau_1 = (g11 + g11) / re_avg - (2.0 / 3.0) * div / re_avg  # tau(1, 1)
        tau_2 = (g21 + g12) / re_avg  # tau(1, 2)
    else:
        tau_1 = (g12 + g21) / re_avg  # tau(2, 1)
        tau_2 = (g22 + g22) / re_avg - (2.0 / 3.0) * div / re_avg  # tau(2, 2)
    return -tau_1, -tau_2, -(vs_u * tau_1) - vs_v * tau_2


def rhs(q, viscous=True):
    """MFC's right-hand side dq/dt in every cell (s_compute_rhs), in its order of floating-point accumulation."""
    h = spacing(q)
    inv = 1.0 / h
    P = to_primitive(q)
    alpha = q[..., 5:7, :, :]
    out = None
    for axis, nrm in ((X, 2), (Y, 3)):
        right, left = weno(P, axis)
        flux, vel_normal, vel_tangent, re_avg = hllc(right, torch.roll(left, -1, axis), nrm)
        d = inv * (torch.roll(flux, 1, axis) - flux)
        d_adv = (inv * alpha) * (vel_normal - torch.roll(vel_normal, 1, axis)).unsqueeze(-3)
        if out is None:  # the x sweep sets the RHS, then adds the volume-fraction term
            out = torch.cat([d[..., :5, :, :], d[..., 5:, :, :] + d_adv], -3)
        else:  # the y sweep adds its flux difference, then its volume-fraction term
            s = out + d
            out = torch.cat([s[..., :5, :, :], s[..., 5:, :, :] + d_adv], -3)
        if viscous:
            fv = torch.stack(viscous_flux(P, axis, vel_normal, vel_tangent, re_avg, h), -3)
            dv = inv * (torch.roll(fv, 1, axis) - fv)
            out = torch.cat([out[..., :2, :, :], out[..., 2:5, :, :] + dv, out[..., 5:, :, :]], -3)
    return out


def time_step(q, viscous=True):
    """s_compute_dt: CFL times the smallest inviscid and viscous time-step limits over the cells, per batch entry."""
    h = spacing(q)
    P = to_primitive(q)
    ar1, ar2, u, v, p, a1, a2 = P.unbind(-3)
    rho = ar1 + ar2
    c = sound_speed(p, rho, a1 * GAMMA + a2 * GAMMA)
    icfl = CFL * torch.minimum(h / (torch.abs(u) + c), h / (torch.abs(v) + c))
    dt = icfl.amin((-2, -1))
    if viscous:
        nu = (4.0 / (3.0 * reynolds(a1, a2)) + 1.0 / (1.0 / SGM_EPS)) / rho  # 1/Re(2), Re(2) unset: 1/max(-1e6, sgm_eps)
        vcfl = min(CFL, VISC_CAP) / (nu * (1.0 / h**2 + 1.0 / h**2))
        dt = torch.minimum(dt, vcfl.amin((-2, -1)))
    return dt


def rk3(q, dt, viscous=True, correction=None):
    """One SSP-RK3 step (s_tvd_rk, time_stepper = 3). dt broadcasts per batch entry; correction(q) is added to every stage's
    RHS, as nn_source adds a model's output."""

    def f(x):
        r = rhs(x, viscous)
        return r if correction is None else r + correction(x)

    dt = torch.as_tensor(dt, dtype=q.dtype).reshape(dt.shape + (1, 1, 1) if torch.is_tensor(dt) else ())
    q1 = q + dt * f(q)
    q2 = (q1 + 3.0 * q + dt * f(q1)) / 4.0
    return (2.0 * q2 + q + (2.0 * dt) * f(q2)) / 3.0


def rollout(q, t_stop, t_save, viscous=True, correction=None):
    """Run to t_stop with the adaptive step, as MFC does from t = 0: dt from each step's starting state, shortened only to land
    on t_stop, and a save after every step that crosses a multiple of t_save. Returns the save times and states (one sample)."""
    t, last, times, saves = 0.0, 0, [0.0], [q]
    while t < t_stop:
        dt = float(time_step(q.detach(), viscous))
        if t + dt >= t_stop:
            dt = t_stop - t
        q = rk3(q, dt, viscous, correction)
        t += dt
        if int(t / t_save) > last or t >= t_stop:
            times.append(t)
            saves.append(q)
            last = int(t / t_save)
    return times, saves
