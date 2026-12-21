"""BiMocq baseline: grid-based bidirectional flow maps with BFECC-style error correction."""

from ..sim import *
from .backward_map import *


@ti.kernel
def minus_accumulate_u_chage(
    u_x: ti.template(), u_y: ti.template(), u_z: ti.template(), delta_ux: ti.template(), delta_uy: ti.template(), delta_uz: ti.template()
):
    for I in ti.grouped(u_x):
        u_x[I] -= delta_ux[I]
    for I in ti.grouped(u_y):
        u_y[I] -= delta_uy[I]
    for I in ti.grouped(u_z):
        u_z[I] -= delta_uz[I]


ik = 0


def reinit(i):
    global ik
    init_particles_pos_uniform(particles_pos, X, res_x, res_y, particles_per_cell, dx, particles_per_cell_axis, dist_between_neighbor)
    ik = i
    init_particles_imp_grad_m(particles_init_imp, particles_pos, u_x, u_y, u_z, init_C_x, init_C_y, init_C_z, dx)
    reset_T_to_identity(T_x_init, T_y_init, T_z_init)
    reset_T_to_identity(T_x_grad_m, T_y_grad_m, T_z_grad_m)
    reset_map_to_identity(phi_grid)
    reset_map_to_identity(psi)
    copy_to(u_x, init_u_x)
    copy_to(u_y, init_u_y)
    copy_to(u_z, init_u_z)
    delta_ux.fill(0.0)
    delta_uy.fill(0.0)
    delta_uz.fill(0.0)
    reset_F_to_identity(F_x_init, F_y_init, F_z_init)
    reset_F_to_identity(F_x_grad_m, F_y_grad_m, F_z_grad_m)
    particles_force_int_init.fill(0.0)


def advance(i, j, curr_dt, now_t):
    midpoint_velocity(i, curr_dt, now_t)
    backtrack_psi_grid(j, curr_dt)
    march_phi_grid(j, curr_dt)
    advect_u_bimocq(init_u_x, init_u_y, init_u_z, u_x, u_y, u_z, psi, dx)
    add_accumulate_u_chage(u_x, u_y, u_z, delta_ux, delta_uy, delta_uz, psi)
    advect_u_bimocq(u_x, u_y, u_z, err_u_x, err_u_y, err_u_z, phi_grid, dx)
    add_fields(err_u_x, init_u_x, err_u_x, -1.0)
    minus_accumulate_u_chage(err_u_x, err_u_y, err_u_z, delta_ux, delta_uy, delta_uz)
    add_fields(err_u_y, init_u_y, err_u_y, -1.0)
    add_fields(err_u_z, init_u_z, err_u_z, -1.0)
    scale_field(err_u_x, 0.5, err_u_x)
    scale_field(err_u_y, 0.5, err_u_y)
    scale_field(err_u_z, 0.5, err_u_z)
    advect_u_bimocq(err_u_x, err_u_y, err_u_z, tmp_u_x, tmp_u_y, tmp_u_z, psi, dx)
    add_fields(u_x, tmp_u_x, err_u_x, -1.0)
    add_fields(u_y, tmp_u_y, err_u_y, -1.0)
    add_fields(u_z, tmp_u_z, err_u_z, -1.0)
    BFECC_limiter(err_u_x, u_x, tmp_u_x)
    BFECC_limiter(err_u_y, u_y, tmp_u_y)
    BFECC_limiter(err_u_z, u_z, tmp_u_z)
    copy_to(tmp_u_x, u_x)
    copy_to(tmp_u_y, u_y)
    copy_to(tmp_u_z, u_z)
    pres_x.fill(0.0)
    pres_y.fill(0.0)
    pres_z.fill(0.0)


def project_first(curr_dt, now_t):
    solver.Poisson_Bimocq(u_x, u_y, u_z, pres_coef, pres_x, pres_y, pres_z, curr_dt, now_t, dx)


def project_final(curr_dt, now_t):
    solver.Poisson_Bimocq(u_x, u_y, u_z, pres_coef, pres_x, pres_y, pres_z, curr_dt, now_t, dx)
    accumulate_delta_u(pres_x, pres_y, pres_z, delta_ux, delta_uy, delta_uz, phi_grid)
