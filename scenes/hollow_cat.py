"""Ink poured on the hollow cat."""

import os
import random

import numpy as np
import taichi as ti

from pfm import params

params.configure(reinit_every=60, reinit_every_grad_m=3, gravity=0.3, laden_particles_max_num=4000000, compute_laden_radius=0.02)

from pfm.params import *
from pfm.scene_base import *
from pfm.levelset import LevelSet


def init_laden_positions(laden_particle_pos, num):
    particle_num = 0
    laden_particle_pos_np = np.zeros(shape=(num, 3), dtype=float)
    while True:
        pipe_length = 40
        pipe_radius = 5
        x, y, z = (
            random.random() * 2 * pipe_radius - pipe_radius + L,
            -random.random() * pipe_length + 2,
            random.random() * 2 * pipe_radius - pipe_radius + L,
        )
        if (x - L) ** 2 + (z - L) ** 2 < pipe_radius**2:
            laden_particle_pos_np[particle_num, :] = np.array([x, y, z])
            particle_num += 1
        if particle_num >= num:
            break
    laden_particle_pos.from_numpy(laden_particle_pos_np)


@ti.kernel
def init_laden_velocity(laden_particle_vel: ti.template(), laden_particle_pos: ti.template(), laden_particle_num: int):
    for I in ti.grouped(laden_particle_vel):
        if I[0] < laden_particle_num:
            laden_particle_vel[I] = ti.Vector([0.0, 0.0, 0.0])


@ti.kernel
def init_grid_velocity(u: ti.template(), X: ti.template()):
    r = DropR
    center = L
    for I in ti.grouped(X):
        x, y, z = (X[I][0], X[I][1], X[I][2])
        pass


@ti.func
def init_pos(pos, now_t):
    return pos


@ti.func
def in_solid(pos, now_t):
    old_pos = init_pos(pos, now_t)
    res = False
    pipe_length = 10
    pipe_radius = 4
    x, y, z = (old_pos[0], old_pos[1], old_pos[2])
    if (x - L) ** 2 + (z - L) ** 2 < pipe_radius**2 and y < 8 and (y > 2):
        res = True
    return res


@ti.kernel
def solid_set_u(boundary_mask: ti.template(), boundary_vel: ti.template(), now_t: float, dx: float):
    for i, j, k in boundary_mask:
        pos = ti.Vector([(i + 0.5) * dx, (j + 0.5) * dx, (k + 0.5) * dx])
        if in_solid(pos, now_t):
            if int(now_t / 100) % 20 == 0:
                boundary_mask[i, j, k] = 1
                boundary_vel[i, j, k] = ti.Vector([0.0, 0.1, 0.0])
            else:
                boundary_mask[i, j, k] = 1
                boundary_vel[i, j, k] = ti.Vector([0.0, 0.0, 0.0])


@ti.func
def laden_boundary_velocity(pos, vel, now_dt, dx):
    p = pos
    v = ti.Vector([vel[0], vel[1], vel[2]])
    pos_2D = ti.Vector([p[0], p[2]])
    c = ti.Vector([L, L])
    if p[1] < 3 and (pos_2D - c).norm() < 6:
        if int(now_dt / 100) % 20 == 0:
            v = ti.Vector([0.0, 0.1, 0.0])
        else:
            v = ti.Vector([0.0, 0.0, 0.0])
    if p[1] > DomainRange and v[1] > 0:
        v[1] = 0.0
    if p[0] < 0 * dx and v[0] < 0:
        v[0] = 0.0
    if p[0] > DomainRange_x - 0 * dx and v[0] > 0:
        v[0] = 0.0
    if p[2] < 0 * dx and v[2] < 0:
        v[2] = 0.0
    if p[2] > DomainRange_z - 0 * dx and v[2] > 0:
        v[2] = 0.0
    return v


@ti.func
def laden_boundary_position(pos):
    p = ti.Vector([pos[0], pos[1], pos[2]])
    if p[1] > DomainRange:
        p[1] = DomainRange
    if p[0] < 0:
        p[0] = 0.0
    if p[0] > DomainRange_x:
        p[0] = DomainRange_x
    if p[2] < 0:
        p[2] = 0.0
    if p[2] > DomainRange_z:
        p[2] = DomainRange_z
    return p


level_set = None


def setup_solid(boundary_mask, boundary_vel, dx):
    global level_set
    v, f = load_obj(os.path.join(ASSET_DIR, "cat.obj"))
    v[:, [1, 2]] = v[:, [2, 1]]
    max_x = np.max(v[:, 0])
    min_x = np.min(v[:, 0])
    max_y = np.max(v[:, 1])
    min_y = np.min(v[:, 1])
    max_z = np.max(v[:, 2])
    min_z = np.min(v[:, 2])
    ratio_y = (max_y - min_y) / (max_z - min_z)
    ratio_x = (max_x - min_x) / (max_z - min_z)
    v[:, 0] = (v[:, 0] - min_x) / (max_x - min_x) * 101 * ratio_x + (128 - 101 * ratio_x) / 2
    v[:, 1] = 256 - (v[:, 1] - min_y) / (max_y - min_y) * 101 * ratio_y
    v[:, 2] = (v[:, 2] - min_z) / (max_z - min_z) * 101 + 24
    new_mesh_v = ti.Vector.field(3, float, shape=v.shape[0])
    mesh_f = ti.Vector.field(3, int, shape=f.shape[0])
    new_mesh_v.from_numpy(v)
    mesh_f.from_numpy(f)
    level_set = LevelSet([res_x, res_y, res_z], dx, mesh_f)
    level_set.redistance(new_mesh_v)
    level_set.fill_occu1(boundary_mask)


def solid_laden_particle_set(laden_particles_pos, laden_particles_vel, now_t):
    set_u_solid_by_ls(laden_particles_pos, laden_particles_vel, level_set.phi, DomainRange / res_y)
