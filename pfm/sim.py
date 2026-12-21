import taichi as ti
from .params import *
from .taichi_utils import *
from .mgpcg import *
from .init_utils import *
from .io_utils import *
from .laden import *
from .baseline_kernels import *

dx = DomainRange / res_y
particles_per_cell_axis = 2
dist_between_neighbor = dx / particles_per_cell_axis
boundary_types = ti.Matrix([[2, 2], [2, 2], [2, 2]], ti.i32)
boundary_mask = ti.field(float, shape=(res_x, res_y, res_z))
boundary_vel = ti.Vector.field(3, float, shape=(res_x, res_y, res_z))
solver = MGPCG_3(boundary_types=boundary_types, boundary_mask=boundary_mask, boundary_vel=boundary_vel, N=[res_x, res_y, res_z], base_level=3)
X = ti.Vector.field(3, float, shape=(res_x, res_y, res_z))
X_x = ti.Vector.field(3, float, shape=(res_x + 1, res_y, res_z))
X_y = ti.Vector.field(3, float, shape=(res_x, res_y + 1, res_z))
X_z = ti.Vector.field(3, float, shape=(res_x, res_y, res_z + 1))
center_coords_func(X, dx)
x_coords_func(X_x, dx)
y_coords_func(X_y, dx)
z_coords_func(X_z, dx)
initial_particle_num = res_x * res_y * res_z * particles_per_cell
particle_num = initial_particle_num * total_particles_num_ratio
particles_pos = ti.Vector.field(3, float, shape=particle_num)
particles_init_imp = ti.Vector.field(3, float, shape=particle_num)
particles_init_imp_grad_m = ti.Vector.field(3, float, shape=particle_num)
T_x = ti.Vector.field(3, float, shape=particle_num)
T_y = ti.Vector.field(3, float, shape=particle_num)
T_z = ti.Vector.field(3, float, shape=particle_num)
T_x_init = ti.Vector.field(3, float, shape=particle_num)
T_y_init = ti.Vector.field(3, float, shape=particle_num)
T_z_init = ti.Vector.field(3, float, shape=particle_num)
T_x_grad_m = ti.Vector.field(3, float, shape=particle_num)
T_y_grad_m = ti.Vector.field(3, float, shape=particle_num)
T_z_grad_m = ti.Vector.field(3, float, shape=particle_num)
T_x_grid = ti.Vector.field(3, float, shape=(res_x + 1, res_y, res_z))
T_y_grid = ti.Vector.field(3, float, shape=(res_x, res_y + 1, res_z))
T_z_grid = ti.Vector.field(3, float, shape=(res_x, res_y, res_z + 1))
psi_x_grid = ti.Vector.field(3, float, shape=(res_x + 1, res_y, res_z))
psi_y_grid = ti.Vector.field(3, float, shape=(res_x, res_y + 1, res_z))
psi_z_grid = ti.Vector.field(3, float, shape=(res_x, res_y, res_z + 1))
u = ti.Vector.field(3, float, shape=(res_x, res_y, res_z))
w = ti.Vector.field(3, float, shape=(res_x, res_y, res_z))
u_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
u_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
u_z = ti.field(float, shape=(res_x, res_y, res_z + 1))
p2g_weight_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
p2g_weight_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
p2g_weight_z = ti.field(float, shape=(res_x, res_y, res_z + 1))
init_C_x = ti.Vector.field(3, float, shape=particle_num)
init_C_y = ti.Vector.field(3, float, shape=particle_num)
init_C_z = ti.Vector.field(3, float, shape=particle_num)
max_speed = ti.field(float, shape=())
max_speed2 = ti.field(float, shape=())
laden_particle_num = ti.field(int, shape=())
laden_particle_ref_radius = ti.field(float, shape=laden_particles_max_num)
gravity_vec = ti.Vector.field(3, float, shape=1)
gravity_vec[0] = ti.Vector([0, gravity, 0])
pres_coef = ti.field(float, shape=(res_x, res_y, res_z))
pu_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
pu_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
pu_z = ti.field(float, shape=(res_x, res_y, res_z + 1))
prev_u_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
prev_u_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
prev_u_z = ti.field(float, shape=(res_x, res_y, res_z + 1))
prev_u = ti.Vector.field(3, float, shape=(res_x, res_y, res_z))
prev_u2 = ti.field(float, shape=(res_x, res_y, res_z))
tau_div_cx = ti.field(float, shape=(res_x, res_y, res_z))
tau_div_cy = ti.field(float, shape=(res_x, res_y, res_z))
tau_div_cz = ti.field(float, shape=(res_x, res_y, res_z))
tau_div_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
tau_div_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
tau_div_z = ti.field(float, shape=(res_x, res_y, res_z + 1))
particles_pres = ti.Vector.field(3, float, shape=particle_num)
pres_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
pres_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
pres_z = ti.field(float, shape=(res_x, res_y, res_z + 1))
pres_x_no_gradu = ti.field(float, shape=(res_x + 1, res_y, res_z))
pres_y_no_gradu = ti.field(float, shape=(res_x, res_y + 1, res_z))
pres_z_no_gradu = ti.field(float, shape=(res_x, res_y, res_z + 1))
particles_force_int = ti.Vector.field(3, float, shape=particle_num)
particles_force_int_init = ti.Vector.field(3, float, shape=particle_num)
particles_force_int_gird_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
particles_force_int_gird_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
particles_force_int_gird_z = ti.field(float, shape=(res_x, res_y, res_z + 1))
particles_force_int_init.fill(0.0)
F_x = ti.Vector.field(3, float, shape=particle_num)
F_y = ti.Vector.field(3, float, shape=particle_num)
F_z = ti.Vector.field(3, float, shape=particle_num)
F_x_init = ti.Vector.field(3, float, shape=particle_num)
F_y_init = ti.Vector.field(3, float, shape=particle_num)
F_z_init = ti.Vector.field(3, float, shape=particle_num)
F_x_grad_m = ti.Vector.field(3, float, shape=particle_num)
F_y_grad_m = ti.Vector.field(3, float, shape=particle_num)
F_z_grad_m = ti.Vector.field(3, float, shape=particle_num)
laden_particles_pos = ti.Vector.field(3, float, shape=laden_particles_max_num)
laden_particles_vel = ti.Vector.field(3, float, shape=laden_particles_max_num)
laden_particles_vel_tem = ti.Vector.field(3, float, shape=laden_particles_max_num)
laden_particles_vel_diff = ti.Vector.field(3, float, shape=laden_particles_max_num)
laden_particles_acc = ti.Vector.field(3, float, shape=laden_particles_max_num)
drag_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
drag_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
drag_z = ti.field(float, shape=(res_x, res_y, res_z + 1))
laden_vis = ti.field(float, shape=(res_x, res_y, res_z))
laden_volume_fraction = ti.field(float, shape=(res_x, res_y, res_z))
particle_sand_viscous = ti.Vector.field(3, float, shape=laden_particles_max_num)


@ti.kernel
def clamp(f: ti.template(), new_f: ti.template()):
    for i, j, k in new_f:
        new_f[i, j, k] = f[i, j, k]


def add_force_field(curr_dt, M_x, M_y, M_z, u_x, u_y, u_z, pres_x, pres_y, pres_z, pres_x_no_gradu, pres_y_no_gradu, pres_z_no_gradu):
    add_fields(u_x, M_x, u_x, curr_dt)
    add_fields(u_y, M_y, u_y, curr_dt)
    add_fields(u_z, M_z, u_z, curr_dt)
    add_fields(pres_x, M_x, pres_x, curr_dt)
    add_fields(pres_y, M_y, pres_y, curr_dt)
    add_fields(pres_z, M_z, pres_z, curr_dt)
    add_fields(pres_x_no_gradu, M_x, pres_x_no_gradu, 1.0)
    add_fields(pres_y_no_gradu, M_y, pres_y_no_gradu, 1.0)
    add_fields(pres_z_no_gradu, M_z, pres_z_no_gradu, 1.0)


def add_force_field_only_u(curr_dt, M_x, M_y, M_z, u_x, u_y, u_z):
    add_fields(u_x, M_x, u_x, curr_dt)
    add_fields(u_y, M_y, u_y, curr_dt)
    add_fields(u_z, M_z, u_z, curr_dt)


@ti.kernel
def G2P_pressure(particles_pos: ti.template(), pres_x: ti.template(), pres_y: ti.template(), pres_z: ti.template(), particles_pres: ti.template()):
    for i in particles_pos:
        particles_pres[i][0], grad_u_x_p = interp_grad_2(pres_x, particles_pos[i], dx, BL_x=0, BL_y=0.5, BL_z=0.5)
        particles_pres[i][1], grad_u_y_p = interp_grad_2(pres_y, particles_pos[i], dx, BL_x=0.5, BL_y=0, BL_z=0.5)
        particles_pres[i][2], grad_u_z_p = interp_grad_2(pres_z, particles_pos[i], dx, BL_x=0.5, BL_y=0.5, BL_z=0)


@ti.kernel
def int_force(particles_pres: ti.template(), particles_force_int: ti.template(), F_x: ti.template(), F_y: ti.template(), F_z: ti.template()):
    for i in particles_force_int:
        particles_force = ti.Vector([0.0, 0.0, 0.0])
        particles_force += particles_pres[i]
        particles_force_int[i] += ti.Matrix.rows([F_x[i], F_y[i], F_z[i]]) @ particles_force


@ti.kernel
def update_F(
    F_x_init: ti.template(),
    F_y_init: ti.template(),
    F_z_init: ti.template(),
    F_x_grad_m: ti.template(),
    F_y_grad_m: ti.template(),
    F_z_grad_m: ti.template(),
):
    for i in T_x_init:
        F_grad_m = ti.Matrix.rows([F_x_grad_m[i], F_y_grad_m[i], F_z_grad_m[i]])
        F_init = ti.Matrix.rows([F_x_init[i], F_y_init[i], F_z_init[i]])
        F = F_init @ F_grad_m
        F_x_init[i] = F[0, :]
        F_y_init[i] = F[1, :]
        F_z_init[i] = F[2, :]


@ti.kernel
def calculate_T(
    T_x: ti.template(),
    T_y: ti.template(),
    T_z: ti.template(),
    T_x_init: ti.template(),
    T_y_init: ti.template(),
    T_z_init: ti.template(),
    T_x_grad_m: ti.template(),
    T_y_grad_m: ti.template(),
    T_z_grad_m: ti.template(),
):
    for i in T_x_init:
        T_grad_m = ti.Matrix.cols([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
        T_init = ti.Matrix.cols([T_x_init[i], T_y_init[i], T_z_init[i]])
        T = T_grad_m @ T_init
        T_x[i] = T[:, 0]
        T_y[i] = T[:, 1]
        T_z[i] = T[:, 2]


@ti.kernel
def calculate_F(
    F_x: ti.template(),
    F_y: ti.template(),
    F_z: ti.template(),
    F_x_init: ti.template(),
    F_y_init: ti.template(),
    F_z_init: ti.template(),
    F_x_grad_m: ti.template(),
    F_y_grad_m: ti.template(),
    F_z_grad_m: ti.template(),
):
    for i in T_x_init:
        F_grad_m = ti.Matrix.rows([F_x_grad_m[i], F_y_grad_m[i], F_z_grad_m[i]])
        F_init = ti.Matrix.rows([F_x_init[i], F_y_init[i], F_z_init[i]])
        F = F_init @ F_grad_m
        F_x[i] = F[0, :]
        F_y[i] = F[1, :]
        F_z[i] = F[2, :]


@ti.kernel
def reset_F_to_identity(F_x: ti.template(), F_y: ti.template(), F_z: ti.template()):
    for I in ti.grouped(F_x):
        F_x[I] = ti.Vector.unit(3, 0)
    for I in ti.grouped(F_y):
        F_y[I] = ti.Vector.unit(3, 1)
    for I in ti.grouped(F_z):
        F_z[I] = ti.Vector.unit(3, 2)


@ti.kernel
def calculate_pressure_coef(coef: ti.template()):
    for I in ti.grouped(coef):
        coef[I] = 1.0


@ti.kernel
def RK4_F_forward(
    psi: ti.template(),
    F_x: ti.template(),
    F_y: ti.template(),
    F_z: ti.template(),
    u_x0: ti.template(),
    u_y0: ti.template(),
    u_z0: ti.template(),
    dt: float,
):
    for i in psi:
        u1, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi[i], dx)
        dF_x_dt1 = F_x[i] @ grad_u_at_psi
        dF_y_dt1 = F_y[i] @ grad_u_at_psi
        dF_z_dt1 = F_z[i] @ grad_u_at_psi
        psi_x1 = psi[i] + 0.5 * dt * u1
        F_x1 = F_x[i] + 0.5 * dt * dF_x_dt1
        F_y1 = F_y[i] + 0.5 * dt * dF_y_dt1
        F_z1 = F_z[i] + 0.5 * dt * dF_z_dt1
        u2, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi_x1, dx)
        dF_x_dt2 = F_x1 @ grad_u_at_psi
        dF_y_dt2 = F_y1 @ grad_u_at_psi
        dF_z_dt2 = F_z1 @ grad_u_at_psi
        psi_x2 = psi[i] + 0.5 * dt * u2
        F_x2 = F_x[i] + 0.5 * dt * dF_x_dt2
        F_y2 = F_y[i] + 0.5 * dt * dF_y_dt2
        F_z2 = F_z[i] + 0.5 * dt * dF_z_dt2
        u3, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi_x2, dx)
        dF_x_dt3 = F_x2 @ grad_u_at_psi
        dF_y_dt3 = F_y2 @ grad_u_at_psi
        dF_z_dt3 = F_z2 @ grad_u_at_psi
        psi_x3 = psi[i] + 1.0 * dt * u3
        F_x3 = F_x[i] + 1.0 * dt * dF_x_dt3
        F_y3 = F_y[i] + 1.0 * dt * dF_y_dt3
        F_z3 = F_z[i] + 1.0 * dt * dF_z_dt3
        u4, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi_x3, dx)
        dF_x_dt4 = F_x3 @ grad_u_at_psi
        dF_y_dt4 = F_y3 @ grad_u_at_psi
        dF_z_dt4 = F_z3 @ grad_u_at_psi
        F_x[i] = F_x[i] + dt * 1.0 / 6 * (dF_x_dt1 + 2 * dF_x_dt2 + 2 * dF_x_dt3 + dF_x_dt4)
        F_y[i] = F_y[i] + dt * 1.0 / 6 * (dF_y_dt1 + 2 * dF_y_dt2 + 2 * dF_y_dt3 + dF_y_dt4)
        F_z[i] = F_z[i] + dt * 1.0 / 6 * (dF_z_dt1 + 2 * dF_z_dt2 + 2 * dF_z_dt3 + dF_z_dt4)


def stretch_F(particles_pos, F_x, F_y, F_z, u_x, u_y, u_z, dt):
    RK4_F_forward(particles_pos, F_x, F_y, F_z, u_x, u_y, u_z, dt)


@ti.kernel
def calc_max_particle_speed(u: ti.template()):
    max_speed2[None] = 0.001
    for I in ti.grouped(u):
        ti.atomic_max(max_speed2[None], u[I].norm())


@ti.kernel
def calc_max_speed(u_x: ti.template(), u_y: ti.template(), u_z: ti.template()):
    max_speed[None] = 0.001
    for i, j, k in ti.ndrange(res_x, res_y, res_z):
        u = 0.5 * (u_x[i, j, k] + u_x[i + 1, j, k])
        v = 0.5 * (u_y[i, j, k] + u_y[i, j + 1, k])
        w = 0.5 * (u_z[i, j, k] + u_z[i, j, k + 1])
        speed = ti.sqrt(u**2 + v**2 + w**2)
        ti.atomic_max(max_speed[None], speed)


@ti.kernel
def reset_to_identity_grid(
    psi_x: ti.template(), psi_y: ti.template(), psi_z: ti.template(), T_x: ti.template(), T_y: ti.template(), T_z: ti.template()
):
    for I in ti.grouped(psi_x):
        psi_x[I] = X_x[I]
    for I in ti.grouped(psi_y):
        psi_y[I] = X_y[I]
    for I in ti.grouped(psi_z):
        psi_z[I] = X_z[I]
    for I in ti.grouped(T_x):
        T_x[I] = ti.Vector.unit(3, 0)
    for I in ti.grouped(T_y):
        T_y[I] = ti.Vector.unit(3, 1)
    for I in ti.grouped(T_z):
        T_z[I] = ti.Vector.unit(3, 2)


@ti.kernel
def reset_T_to_identity(T_x: ti.template(), T_y: ti.template(), T_z: ti.template()):
    for I in ti.grouped(T_x):
        T_x[I] = ti.Vector.unit(3, 0)
    for I in ti.grouped(T_y):
        T_y[I] = ti.Vector.unit(3, 1)
    for I in ti.grouped(T_z):
        T_z[I] = ti.Vector.unit(3, 2)


@ti.kernel
def RK4_grid(psi_x: ti.template(), T_x: ti.template(), u_x0: ti.template(), u_y0: ti.template(), u_z0: ti.template(), dt: float):
    neg_dt = -1 * dt
    for I in ti.grouped(psi_x):
        u1, grad_u_at_psi = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x[I], dx)
        dT_x_dt1 = grad_u_at_psi @ T_x[I]
        psi_x1 = psi_x[I] + 0.5 * neg_dt * u1
        T_x1 = T_x[I] + 0.5 * neg_dt * dT_x_dt1
        u2, grad_u_at_psi = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x1, dx)
        dT_x_dt2 = grad_u_at_psi @ T_x1
        psi_x2 = psi_x[I] + 0.5 * neg_dt * u2
        T_x2 = T_x[I] + 0.5 * neg_dt * dT_x_dt2
        u3, grad_u_at_psi = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x2, dx)
        dT_x_dt3 = grad_u_at_psi @ T_x2
        psi_x3 = psi_x[I] + 1.0 * neg_dt * u3
        T_x3 = T_x[I] + 1.0 * neg_dt * dT_x_dt3
        u4, grad_u_at_psi = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x3, dx)
        dT_x_dt4 = grad_u_at_psi @ T_x3
        psi_x[I] = psi_x[I] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
        T_x[I] = T_x[I] + neg_dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)


@ti.kernel
def RK4_T_forward(
    psi: ti.template(),
    T_x: ti.template(),
    T_y: ti.template(),
    T_z: ti.template(),
    u_x0: ti.template(),
    u_y0: ti.template(),
    u_z0: ti.template(),
    dt: float,
):
    for i in psi:
        u1, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi[i], dx)
        dT_x_dt1 = grad_u_at_psi @ T_x[i]
        dT_y_dt1 = grad_u_at_psi @ T_y[i]
        dT_z_dt1 = grad_u_at_psi @ T_z[i]
        psi_x1 = psi[i] + 0.5 * dt * u1
        T_x1 = T_x[i] - 0.5 * dt * dT_x_dt1
        T_y1 = T_y[i] - 0.5 * dt * dT_y_dt1
        T_z1 = T_z[i] - 0.5 * dt * dT_z_dt1
        u2, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi_x1, dx)
        dT_x_dt2 = grad_u_at_psi @ T_x1
        dT_y_dt2 = grad_u_at_psi @ T_y1
        dT_z_dt2 = grad_u_at_psi @ T_z1
        psi_x2 = psi[i] + 0.5 * dt * u2
        T_x2 = T_x[i] - 0.5 * dt * dT_x_dt2
        T_y2 = T_y[i] - 0.5 * dt * dT_y_dt2
        T_z2 = T_z[i] - 0.5 * dt * dT_z_dt2
        u3, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi_x2, dx)
        dT_x_dt3 = grad_u_at_psi @ T_x2
        dT_y_dt3 = grad_u_at_psi @ T_y2
        dT_z_dt3 = grad_u_at_psi @ T_z2
        psi_x3 = psi[i] + 1.0 * dt * u3
        T_x3 = T_x[i] - 1.0 * dt * dT_x_dt3
        T_y3 = T_y[i] - 1.0 * dt * dT_y_dt3
        T_z3 = T_z[i] - 1.0 * dt * dT_z_dt3
        u4, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi_x3, dx)
        dT_x_dt4 = grad_u_at_psi @ T_x3
        dT_y_dt4 = grad_u_at_psi @ T_y3
        dT_z_dt4 = grad_u_at_psi @ T_z3
        psi[i] = psi[i] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
        T_x[i] = T_x[i] - dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)
        T_y[i] = T_y[i] - dt * 1.0 / 6 * (dT_y_dt1 + 2 * dT_y_dt2 + 2 * dT_y_dt3 + dT_y_dt4)
        T_z[i] = T_z[i] - dt * 1.0 / 6 * (dT_z_dt1 + 2 * dT_z_dt2 + 2 * dT_z_dt3 + dT_z_dt4)


@ti.kernel
def advect_u(
    u_x0: ti.template(),
    u_y0: ti.template(),
    u_z0: ti.template(),
    u_x1: ti.template(),
    u_y1: ti.template(),
    u_z1: ti.template(),
    T_x: ti.template(),
    T_y: ti.template(),
    T_z: ti.template(),
    psi_x: ti.template(),
    psi_y: ti.template(),
    psi_z: ti.template(),
    dx: float,
):
    for I in ti.grouped(u_x1):
        u_at_psi, _ = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x[I], dx)
        u_x1[I] = T_x[I].dot(u_at_psi)
    for I in ti.grouped(u_y1):
        u_at_psi, _ = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_y[I], dx)
        u_y1[I] = T_y[I].dot(u_at_psi)
    for I in ti.grouped(u_z1):
        u_at_psi, _ = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_z[I], dx)
        u_z1[I] = T_z[I].dot(u_at_psi)


def stretch_T_and_advect_particles(particles_pos, T_x, T_y, T_z, u_x, u_y, u_z, dt):
    RK4_T_forward(particles_pos, T_x, T_y, T_z, u_x, u_y, u_z, dt)


@ti.kernel
def update_T(
    T_x_init: ti.template(),
    T_y_init: ti.template(),
    T_z_init: ti.template(),
    T_x_grad_m: ti.template(),
    T_y_grad_m: ti.template(),
    T_z_grad_m: ti.template(),
):
    for i in T_x_init:
        T_grad_m = ti.Matrix.cols([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
        T_init = ti.Matrix.cols([T_x_init[i], T_y_init[i], T_z_init[i]])
        T = T_grad_m @ T_init
        T_x_init[i] = T[:, 0]
        T_y_init[i] = T[:, 1]
        T_z_init[i] = T[:, 2]


@ti.kernel
def P2G(
    particles_init_imp: ti.template(),
    particles_init_imp_grad_m: ti.template(),
    particles_pos: ti.template(),
    u_x: ti.template(),
    u_y: ti.template(),
    u_z: ti.template(),
    p2g_weight_x: ti.template(),
    p2g_weight_y: ti.template(),
    p2g_weight_z: ti.template(),
    T_x_grad_m: ti.template(),
    T_y_grad_m: ti.template(),
    T_z_grad_m: ti.template(),
    T_x_init: ti.template(),
    T_y_init: ti.template(),
    T_z_init: ti.template(),
    use_APIC: bool,
):
    u_x.fill(0.0)
    u_y.fill(0.0)
    u_z.fill(0.0)
    p2g_weight_x.fill(0.0)
    p2g_weight_y.fill(0.0)
    p2g_weight_z.fill(0.0)
    for i in particles_init_imp:
        base_cell_id = int(particles_pos[i] / dx)
        T_grad_m = ti.Matrix.rows([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
        T_grad_m_transpose = ti.Matrix.cols([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
        init_C = ti.Matrix.rows([init_C_x[i], init_C_y[i], init_C_z[i]])
        T_init_C_T = T_grad_m_transpose @ (init_C @ T_grad_m)
        T_init = ti.Matrix.cols([T_x_init[i], T_y_init[i], T_z_init[i]])
        T_transpose = T_grad_m_transpose @ T_init
        particles_imp = T_transpose @ particles_init_imp[i]
        pos = particles_pos[i] / dx
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] <= res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] < res_z):
                weight = N_2(pos[0] - face_id[0]) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                dpos = ti.Vector([face_id[0] - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                p2g_weight_x[face_id] += weight
                delta = T_init_C_T[0, :].dot(dpos)
                if use_APIC:
                    u_x[face_id] += (particles_imp[0] + delta) * weight
                else:
                    u_x[face_id] += particles_imp[0] * weight
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 2))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] < res_x and 0 <= face_id[1] <= res_y and (0 <= face_id[2] < res_z):
                weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1]) * N_2(pos[2] - face_id[2] - 0.5)
                dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                p2g_weight_y[face_id] += weight
                delta = T_init_C_T[1, :].dot(dpos)
                if use_APIC:
                    u_y[face_id] += (particles_imp[1] + delta) * weight
                else:
                    u_y[face_id] += particles_imp[1] * weight
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] < res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] <= res_z):
                weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2])
                dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] - pos[2]]) * dx
                p2g_weight_z[face_id] += weight
                delta = T_init_C_T[2, :].dot(dpos)
                if use_APIC:
                    u_z[face_id] += (particles_imp[2] + delta) * weight
                else:
                    u_z[face_id] += particles_imp[2] * weight
    for I in ti.grouped(p2g_weight_x):
        if p2g_weight_x[I] > 0:
            u_x[I] /= p2g_weight_x[I]
    for I in ti.grouped(p2g_weight_y):
        if p2g_weight_y[I] > 0:
            u_y[I] /= p2g_weight_y[I]
    for I in ti.grouped(p2g_weight_z):
        if p2g_weight_z[I] > 0:
            u_z[I] /= p2g_weight_z[I]


def midpoint_velocity(i, curr_dt, now_t):
    reset_to_identity_grid(psi_x_grid, psi_y_grid, psi_z_grid, T_x_grid, T_y_grid, T_z_grid)
    RK4_grid(psi_x_grid, T_x_grid, u_x, u_y, u_z, 0.5 * curr_dt)
    RK4_grid(psi_y_grid, T_y_grid, u_x, u_y, u_z, 0.5 * curr_dt)
    RK4_grid(psi_z_grid, T_z_grid, u_x, u_y, u_z, 0.5 * curr_dt)
    copy_to(u_x, p2g_weight_x)
    copy_to(u_y, p2g_weight_y)
    copy_to(u_z, p2g_weight_z)
    advect_u(p2g_weight_x, p2g_weight_y, p2g_weight_z, u_x, u_y, u_z, T_x_grid, T_y_grid, T_z_grid, psi_x_grid, psi_y_grid, psi_z_grid, dx)
    get_central_vector(u_x, u_y, u_z, u)
    calculate_viscous_force_kernel(u, tau_div_cx, tau_div_cy, tau_div_cz, tau_div_x, tau_div_y, tau_div_z, dx)
    add_force_field_only_u(curr_dt * 0.5, tau_div_x, tau_div_y, tau_div_z, u_x, u_y, u_z)
    solver.Poisson(u_x, u_y, u_z, now_t, dx)
    copy_to(laden_particles_vel, laden_particles_vel_tem)
    particle_sand_viscous.fill(0.0)
    update_particles_acc(
        u_x,
        u_y,
        u_z,
        laden_particles_vel_tem,
        laden_particles_pos,
        particle_sand_viscous,
        laden_particles_acc,
        dx,
        curr_dt * 0.5,
        i,
        laden_particle_num[None],
        high_Re,
    )
    update_particles_velocity(laden_particles_acc, laden_particles_vel_tem, laden_particles_pos, curr_dt * 0.5, now_t, dx, laden_particle_num[None])
    calculate_velocity_diff(
        u_x, u_y, u_z, laden_particles_vel_tem, laden_particles_vel_diff, laden_particles_pos, dx, laden_particle_num[None], high_Re
    )
    P2G_laden_volume_fraction(laden_particles_pos, laden_volume_fraction, laden_particle_ref_radius, dx, laden_particle_num[None], True)
    laden_particles_back_with_computing_particle(
        drag_x,
        drag_y,
        drag_z,
        u_x,
        u_y,
        u_z,
        laden_particles_vel_tem,
        laden_particles_vel_diff,
        laden_particles_pos,
        laden_particle_ref_radius,
        dx,
        laden_particle_num[None],
        laden_volume_fraction,
    )
    solver.Poisson(u_x, u_y, u_z, now_t, dx)


phi = ti.Vector.field(3, float, shape=particle_num)
