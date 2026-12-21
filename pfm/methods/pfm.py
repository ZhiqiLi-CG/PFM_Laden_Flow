"""Particle flow map (the paper's method): velocity carried by flow-map particles with path-integrated forces."""

from ..sim import *

ik = 0


def reinit(i):
    global ik
    init_particles_pos_uniform(particles_pos, X, res_x, res_y, particles_per_cell, dx, particles_per_cell_axis, dist_between_neighbor)
    ik = i
    init_particles_imp(particles_init_imp, particles_pos, u_x, u_y, u_z, init_C_x, init_C_y, init_C_z, dx)
    reset_T_to_identity(T_x_init, T_y_init, T_z_init)
    reset_T_to_identity(T_x_grad_m, T_y_grad_m, T_z_grad_m)
    reset_F_to_identity(F_x_init, F_y_init, F_z_init)
    reset_F_to_identity(F_x_grad_m, F_y_grad_m, F_z_grad_m)
    particles_force_int_init.fill(0.0)


def advance(i, j, curr_dt, now_t):
    global ik
    k = (i - ik) % reinit_every_grad_m
    if k == 0:
        init_particles_imp_grad_m(particles_init_imp_grad_m, particles_pos, u_x, u_y, u_z, init_C_x, init_C_y, init_C_z, dx)
        update_T(T_x_init, T_y_init, T_z_init, T_x_grad_m, T_y_grad_m, T_z_grad_m)
        reset_T_to_identity(T_x_grad_m, T_y_grad_m, T_z_grad_m)
        update_F(F_x_init, F_y_init, F_z_init, F_x_grad_m, F_y_grad_m, F_z_grad_m)
        reset_F_to_identity(F_x_grad_m, F_y_grad_m, F_z_grad_m)
    midpoint_velocity(i, curr_dt, now_t)
    stretch_F(particles_pos, F_x_grad_m, F_y_grad_m, F_z_grad_m, u_x, u_y, u_z, curr_dt)
    stretch_T_and_advect_particles(particles_pos, T_x_grad_m, T_y_grad_m, T_z_grad_m, u_x, u_y, u_z, curr_dt)
    calculate_T(T_x, T_y, T_z, T_x_init, T_y_init, T_z_init, T_x_grad_m, T_y_grad_m, T_z_grad_m)
    calculate_F(F_x, F_y, F_z, F_x_init, F_y_init, F_z_init, F_x_grad_m, F_y_grad_m, F_z_grad_m)
    copy_to(u_x, prev_u_x)
    copy_to(u_y, prev_u_y)
    copy_to(u_z, prev_u_z)
    P2G(
        particles_init_imp,
        particles_init_imp_grad_m,
        particles_pos,
        u_x,
        u_y,
        u_z,
        p2g_weight_x,
        p2g_weight_y,
        p2g_weight_z,
        T_x_grad_m,
        T_y_grad_m,
        T_z_grad_m,
        T_x_init,
        T_y_init,
        T_z_init,
        True,
    )
    P2G(
        particles_force_int_init,
        particles_init_imp_grad_m,
        particles_pos,
        particles_force_int_gird_x,
        particles_force_int_gird_y,
        particles_force_int_gird_z,
        p2g_weight_x,
        p2g_weight_y,
        p2g_weight_z,
        T_x_grad_m,
        T_y_grad_m,
        T_z_grad_m,
        T_x_init,
        T_y_init,
        T_z_init,
        False,
    )
    add_fields(u_x, particles_force_int_gird_x, u_x, 1.0)
    add_fields(u_y, particles_force_int_gird_y, u_y, 1.0)
    add_fields(u_z, particles_force_int_gird_z, u_z, 1.0)
    pres_x.fill(0.0)
    pres_y.fill(0.0)
    pres_z.fill(0.0)
    pres_x_no_gradu.fill(0.0)
    pres_y_no_gradu.fill(0.0)
    pres_z_no_gradu.fill(0.0)
    get_central_vector(prev_u_x, prev_u_y, prev_u_z, prev_u)
    vec_norm_square(prev_u, prev_u2)


def project_first(curr_dt, now_t):
    solver.Poisson_Den(
        u_x, u_y, u_z, prev_u2, pres_coef, pres_x, pres_x_no_gradu, pres_y, pres_y_no_gradu, pres_z, pres_z_no_gradu, curr_dt, now_t, dx
    )


def project_final(curr_dt, now_t):
    solver.Poisson_Den2(
        u_x, u_y, u_z, prev_u2, pres_coef, pres_x, pres_x_no_gradu, pres_y, pres_y_no_gradu, pres_z, pres_z_no_gradu, curr_dt, now_t, dx
    )
    G2P_pressure(particles_pos, pres_x, pres_y, pres_z, particles_pres)
    int_force(particles_pres, particles_force_int_init, F_x, F_y, F_z)
