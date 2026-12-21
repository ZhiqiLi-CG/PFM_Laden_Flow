import taichi as ti
from ..sim import *

psi = ti.Vector.field(3, float, shape=(res_x, res_y, res_z))
tmp_psi = ti.Vector.field(3, float, shape=(res_x, res_y, res_z))
new_psi = ti.Vector.field(3, float, shape=(res_x, res_y, res_z))
phi_grid = ti.Vector.field(3, float, shape=(res_x, res_y, res_z))
delta_ux = ti.field(float, shape=(res_x + 1, res_y, res_z))
delta_uy = ti.field(float, shape=(res_x, res_y + 1, res_z))
delta_uz = ti.field(float, shape=(res_x, res_y, res_z + 1))
init_u_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
init_u_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
init_u_z = ti.field(float, shape=(res_x, res_y, res_z + 1))
err_u_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
err_u_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
err_u_z = ti.field(float, shape=(res_x, res_y, res_z + 1))
tmp_u_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
tmp_u_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
tmp_u_z = ti.field(float, shape=(res_x, res_y, res_z + 1))


@ti.kernel
def BFECC_limiter(u: ti.template(), u1: ti.template(), u2: ti.template()):
    for i, j, k in u:
        u1_l = sample(u1, i - 1, j, k)
        u1_r = sample(u1, i + 1, j, k)
        u1_b = sample(u1, i, j - 1, k)
        u1_t = sample(u1, i, j + 1, k)
        u1_a = sample(u1, i, j, k - 1)
        u1_c = sample(u1, i, j, k + 1)
        maxi = ti.math.max(u1_l, u1_r, u1_b, u1_t, u1_a, u1_c)
        mini = ti.math.min(u1_l, u1_r, u1_b, u1_t, u1_a, u1_c)
        u2[i, j, k] = ti.math.clamp(u[i, j, k], mini, maxi)


@ti.kernel
def reset_map_to_identity(psi: ti.template()):
    for I in ti.grouped(psi):
        psi[I] = X[I]


@ti.kernel
def RK4_grid_no_T(psi_x: ti.template(), u_x0: ti.template(), u_y0: ti.template(), u_z0: ti.template(), dt: float):
    neg_dt = -1 * dt
    for I in ti.grouped(psi_x):
        u1, grad_u_at_psi = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x[I], dx)
        psi_x1 = psi_x[I] + 0.5 * neg_dt * u1
        u2, grad_u_at_psi = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x1, dx)
        psi_x2 = psi_x[I] + 0.5 * neg_dt * u2
        u3, grad_u_at_psi = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x2, dx)
        psi_x3 = psi_x[I] + 1.0 * neg_dt * u3
        u4, grad_u_at_psi = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x3, dx)
        psi_x[I] = psi_x[I] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)


@ti.kernel
def sample_grid_bilerp(qf: ti.template(), new_qf: ti.template(), pf: ti.template(), dx: float, BL_x: float, BL_y: float, BL_z: float):
    for I in ti.grouped(pf):
        p = pf[I]
        new_qf[I] = interp_1(qf, p, dx, BL_x, BL_y, BL_z)


def backtrack_psi_grid(curr_step, dt):
    reset_map_to_identity(tmp_psi)
    RK4_grid_no_T(tmp_psi, u_x, u_y, u_z, dt)
    sample_grid_bilerp(psi, new_psi, tmp_psi, dx, BL_x=0.5, BL_y=0.5, BL_z=0.5)
    copy_to(new_psi, psi)


def march_phi_grid(curr_step, dt):
    RK4_grid_no_T(phi_grid, u_x, u_y, u_z, -1 * dt)


@ti.kernel
def advect_u_bimocq(
    u_x0: ti.template(),
    u_y0: ti.template(),
    u_z0: ti.template(),
    u_x1: ti.template(),
    u_y1: ti.template(),
    u_z1: ti.template(),
    psi: ti.template(),
    dx: float,
):
    for I in ti.grouped(u_x1):
        i, j, k = I
        psi0 = sample(psi, i - 1, j, k)
        psi1 = sample(psi, i, j, k)
        psi_x = 0.5 * (psi0 + psi1)
        T_x = (psi1 - psi0) / dx
        u_at_psi, _ = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x, dx)
        u_x1[I] = u_at_psi.x
    for I in ti.grouped(u_y1):
        i, j, k = I
        psi0 = sample(psi, i, j - 1, k)
        psi1 = sample(psi, i, j, k)
        psi_y = 0.5 * (psi0 + psi1)
        T_y = (psi1 - psi0) / dx
        u_at_psi, _ = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_y, dx)
        u_y1[I] = u_at_psi.y
    for I in ti.grouped(u_z1):
        i, j, k = I
        psi0 = sample(psi, i, j, k - 1)
        psi1 = sample(psi, i, j, k)
        psi_z = 0.5 * (psi0 + psi1)
        T_z = (psi1 - psi0) / dx
        u_at_psi, _ = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_z, dx)
        u_z1[I] = u_at_psi.z


@ti.kernel
def accumulate_delta_u(
    pres_x: ti.template(),
    pres_y: ti.template(),
    pres_z: ti.template(),
    delta_ux: ti.template(),
    delta_uy: ti.template(),
    delta_uz: ti.template(),
    phi_grid: ti.template(),
):
    for I in ti.grouped(pres_x):
        i, j, k = I
        phi0 = sample(phi_grid, i - 1, j, k)
        phi1 = sample(phi_grid, i, j, k)
        phi_x = 0.5 * (phi0 + phi1)
        pres_at_psi, _ = interp_u_MAC_grad(pres_x, pres_y, pres_z, phi_x, dx)
        delta_ux[I] += pres_at_psi.x
    for I in ti.grouped(pres_y):
        i, j, k = I
        phi0 = sample(phi_grid, i, j - 1, k)
        phi1 = sample(phi_grid, i, j, k)
        phi_x = 0.5 * (phi0 + phi1)
        pres_at_psi, _ = interp_u_MAC_grad(pres_x, pres_y, pres_z, phi_x, dx)
        delta_uy[I] += pres_at_psi.y
    for I in ti.grouped(pres_z):
        i, j, k = I
        phi0 = sample(phi_grid, i, j, k - 1)
        phi1 = sample(phi_grid, i, j, k)
        phi_x = 0.5 * (phi0 + phi1)
        pres_at_psi, _ = interp_u_MAC_grad(pres_x, pres_y, pres_z, phi_x, dx)
        delta_uz[I] += pres_at_psi.z


@ti.kernel
def add_accumulate_u_chage(
    u_x: ti.template(),
    u_y: ti.template(),
    u_z: ti.template(),
    delta_ux: ti.template(),
    delta_uy: ti.template(),
    delta_uz: ti.template(),
    psi: ti.template(),
):
    for I in ti.grouped(u_x):
        i, j, k = I
        psi0 = sample(psi, i - 1, j, k)
        psi1 = sample(psi, i, j, k)
        psi_x = 0.5 * (psi0 + psi1)
        delta_u_at_psi, _ = interp_u_MAC_grad(delta_ux, delta_uy, delta_uz, psi_x, dx)
        u_x[I] += delta_u_at_psi.x
    for I in ti.grouped(u_y):
        i, j, k = I
        psi0 = sample(psi, i, j - 1, k)
        psi1 = sample(psi, i, j, k)
        psi_x = 0.5 * (psi0 + psi1)
        delta_u_at_psi, _ = interp_u_MAC_grad(delta_ux, delta_uy, delta_uz, psi_x, dx)
        u_y[I] += delta_u_at_psi.y
    for I in ti.grouped(u_z):
        i, j, k = I
        psi0 = sample(psi, i, j, k - 1)
        psi1 = sample(psi, i, j, k)
        psi_x = 0.5 * (psi0 + psi1)
        delta_u_at_psi, _ = interp_u_MAC_grad(delta_ux, delta_uy, delta_uz, psi_x, dx)
        u_z[I] += delta_u_at_psi.z
