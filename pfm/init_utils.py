from .taichi_utils import *
from .params import *


@ti.kernel
def init_particles_pos_uniform(
    particles_pos: ti.template(),
    X: ti.template(),
    res_x: int,
    res_y: int,
    particles_per_cell: int,
    dx: float,
    particles_per_cell_axis: int,
    dist_between_neighbor: float,
):
    particles_x_num = particles_per_cell_axis * res_x
    particles_y_num = particles_per_cell_axis * res_y
    for i in particles_pos:
        id_x = i % particles_x_num
        id_yz = i // particles_x_num
        id_y = id_yz % particles_y_num
        id_z = id_yz // particles_y_num
        particles_pos[i] = (ti.Vector([id_x, id_y, id_z]) + 0.5) * dist_between_neighbor


@ti.kernel
def init_particles_imp(
    particles_init_imp: ti.template(),
    particles_pos: ti.template(),
    u_x: ti.template(),
    u_y: ti.template(),
    u_z: ti.template(),
    C_x: ti.template(),
    C_y: ti.template(),
    C_z: ti.template(),
    dx: float,
):
    for i in particles_init_imp:
        particles_init_imp[i], _, new_C_x, new_C_y, new_C_z = interp_u_MAC_grad_imp(u_x, u_y, u_z, particles_pos[i], dx)


@ti.kernel
def init_particles_imp_grad_m(
    particles_imp: ti.template(),
    particles_pos: ti.template(),
    u_x: ti.template(),
    u_y: ti.template(),
    u_z: ti.template(),
    C_x: ti.template(),
    C_y: ti.template(),
    C_z: ti.template(),
    dx: float,
):
    for i in particles_imp:
        particles_imp[i], _, new_C_x, new_C_y, new_C_z = interp_u_MAC_grad_imp(u_x, u_y, u_z, particles_pos[i], dx)
        C_x[i] = new_C_x
        C_y[i] = new_C_y
        C_z[i] = new_C_z
