from .params import *
from .taichi_utils import *
from .mgpcg import *
from .init_utils import *
from .io_utils import *


@ti.kernel
def advect_u_euler(
    u_x: ti.template(),
    u_y: ti.template(),
    u_z: ti.template(),
    new_u_x: ti.template(),
    new_u_y: ti.template(),
    new_u_z: ti.template(),
    dt: float,
    dx: float,
):
    for i, j, k in u_x:
        pos = ti.Vector([i, j + 0.5, k + 0.5]) * dx
        u1, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x, u_y, u_z, pos, dx)
        psi_x1 = pos - 0.5 * dt * u1
        u2, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x, u_y, u_z, psi_x1, dx)
        psi_x2 = pos - 0.5 * dt * u2
        u3, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x, u_y, u_z, psi_x2, dx)
        psi_x3 = pos - 1.0 * dt * u3
        u4, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x, u_y, u_z, psi_x3, dx)
        pos = pos - dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
        new_u_x[i, j, k] = interp_2_scalar(u_x, pos, dx, BL_x=0.0, BL_y=0.5, BL_z=0.5)
    for i, j, k in u_y:
        pos = ti.Vector([i + 0.5, j, k + 0.5]) * dx
        u1, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x, u_y, u_z, pos, dx)
        psi_x1 = pos - 0.5 * dt * u1
        u2, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x, u_y, u_z, psi_x1, dx)
        psi_x2 = pos - 0.5 * dt * u2
        u3, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x, u_y, u_z, psi_x2, dx)
        psi_x3 = pos - 1.0 * dt * u3
        u4, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x, u_y, u_z, psi_x3, dx)
        pos = pos - dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
        new_u_y[i, j, k] = interp_2_scalar(u_y, pos, dx, BL_x=0.5, BL_y=0.0, BL_z=0.5)
    for i, j, k in u_z:
        pos = ti.Vector([i + 0.5, j + 0.5, k]) * dx
        u1, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x, u_y, u_z, pos, dx)
        psi_x1 = pos - 0.5 * dt * u1
        u2, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x, u_y, u_z, psi_x1, dx)
        psi_x2 = pos - 0.5 * dt * u2
        u3, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x, u_y, u_z, psi_x2, dx)
        psi_x3 = pos - 1.0 * dt * u3
        u4, grad_u_at_psi = interp_u_MAC_grad_transpose(u_x, u_y, u_z, psi_x3, dx)
        pos = pos - dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
        new_u_z[i, j, k] = interp_2_scalar(u_z, pos, dx, BL_x=0.5, BL_y=0.5, BL_z=0.0)


@ti.kernel
def advect_particles_epic(
    particles_pos: ti.template(),
    particles_vel: ti.template(),
    u_x: ti.template(),
    u_y: ti.template(),
    u_z: ti.template(),
    C_x: ti.template(),
    C_y: ti.template(),
    C_z: ti.template(),
    dt: float,
    dx: float,
):
    for i in particles_pos:
        v1, grad = interp_u_MAC_grad(u_x, u_y, u_z, particles_pos[i], dx)
        C_x[i], C_y[i], C_z[i] = (grad[0, :], grad[1, :], grad[2, :])
        p2 = particles_pos[i] + v1 * dt * 0.5
        v2, grad = interp_u_MAC_grad(u_x, u_y, u_z, p2, dx)
        p3 = particles_pos[i] + v2 * dt * 0.5
        v3, grad = interp_u_MAC_grad(u_x, u_y, u_z, p3, dx)
        p4 = particles_pos[i] + v3 * dt
        v4, grad = interp_u_MAC_grad(u_x, u_y, u_z, p4, dx)
        particles_pos[i] += (v1 + 2 * v2 + 2 * v3 + v4) / 6.0 * dt
        particles_vel[i] = v1


@ti.kernel
def P2G_epic(
    particles_vel: ti.template(),
    particles_pos: ti.template(),
    u_x: ti.template(),
    u_y: ti.template(),
    u_z: ti.template(),
    p2g_weight_x: ti.template(),
    p2g_weight_y: ti.template(),
    p2g_weight_z: ti.template(),
    C_x: ti.template(),
    C_y: ti.template(),
    C_z: ti.template(),
    dx: float,
):
    u_x.fill(0.0)
    u_y.fill(0.0)
    u_z.fill(0.0)
    p2g_weight_x.fill(0.0)
    p2g_weight_y.fill(0.0)
    p2g_weight_z.fill(0.0)
    for i in particles_vel:
        pos = particles_pos[i] / dx
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] <= res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] < res_z):
                weight = N_2(pos[0] - face_id[0]) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                dpos = ti.Vector([face_id[0] - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                p2g_weight_x[face_id] += weight
                delta = C_x[i].dot(dpos)
                u_x[face_id] += (particles_vel[i][0] + delta) * weight
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 2))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] < res_x and 0 <= face_id[1] <= res_y and (0 <= face_id[2] < res_z):
                weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1]) * N_2(pos[2] - face_id[2] - 0.5)
                dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                p2g_weight_y[face_id] += weight
                delta = C_y[i].dot(dpos)
                u_y[face_id] += (particles_vel[i][1] + delta) * weight
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] < res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] <= res_z):
                weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2])
                dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] - pos[2]]) * dx
                p2g_weight_z[face_id] += weight
                delta = C_z[i].dot(dpos)
                u_z[face_id] += (particles_vel[i][2] + delta) * weight
    for I in ti.grouped(p2g_weight_x):
        if p2g_weight_x[I] > 0:
            scale = 1.0 / p2g_weight_x[I]
            u_x[I] *= scale
    for I in ti.grouped(p2g_weight_y):
        if p2g_weight_y[I] > 0:
            scale = 1.0 / p2g_weight_y[I]
            u_y[I] *= scale
    for I in ti.grouped(p2g_weight_z):
        if p2g_weight_z[I] > 0:
            scale = 1.0 / p2g_weight_z[I]
            u_z[I] *= scale
