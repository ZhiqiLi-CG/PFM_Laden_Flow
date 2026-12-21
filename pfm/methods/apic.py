"""APIC baseline: affine particle-in-cell advection of the fluid velocity."""

from ..sim import *

ik = 0


def reinit(i):
    global ik
    init_particles_pos_uniform(particles_pos, X, res_x, res_y, particles_per_cell, dx, particles_per_cell_axis, dist_between_neighbor)
    ik = i
    init_particles_imp_grad_m(particles_init_imp, particles_pos, u_x, u_y, u_z, init_C_x, init_C_y, init_C_z, dx)
    reset_T_to_identity(T_x_init, T_y_init, T_z_init)
    reset_T_to_identity(T_x_grad_m, T_y_grad_m, T_z_grad_m)
    reset_F_to_identity(F_x_init, F_y_init, F_z_init)
    reset_F_to_identity(F_x_grad_m, F_y_grad_m, F_z_grad_m)
    particles_force_int_init.fill(0.0)


def advance(i, j, curr_dt, now_t):
    advect_particles_epic(particles_pos, particles_init_imp, u_x, u_y, u_z, init_C_x, init_C_y, init_C_z, curr_dt, dx)
    P2G_epic(particles_init_imp, particles_pos, u_x, u_y, u_z, p2g_weight_x, p2g_weight_y, p2g_weight_z, init_C_x, init_C_y, init_C_z, dx)


def project_first(curr_dt, now_t):
    solver.Poisson(u_x, u_y, u_z, now_t, dx)


def project_final(curr_dt, now_t):
    solver.Poisson(u_x, u_y, u_z, now_t, dx)
