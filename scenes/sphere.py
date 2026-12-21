"""Ink passing a sphere obstacle."""

import os
import random

import numpy as np
import taichi as ti

from pfm import params

params.configure()

from pfm.params import *
from pfm.scene_base import *


def init_laden_positions(laden_particle_pos, num):
    particle_num = 0
    laden_particle_pos_np = np.zeros(shape=(num, 3), dtype=float)
    while True:
        r = DropR
        center = L
        x, y, z = (random.random() * r * 2 + center - r, random.random() * r * 2 + 0.05 * DomainRange, random.random() * r * 2 + center - r)
        if (x - center) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center) ** 2 < r**2:
            laden_particle_pos_np[particle_num, :] = np.array([x, y, z])
            particle_num += 1
        if particle_num >= num:
            break
    laden_particle_pos.from_numpy(laden_particle_pos_np)


@ti.kernel
def init_laden_velocity(laden_particle_vel: ti.template(), laden_particle_pos: ti.template(), laden_particle_num: int):
    for I in ti.grouped(laden_particle_vel):
        if I[0] < laden_particle_num:
            laden_particle_vel[I] = ti.Vector([0.0, 1.0, 0.0])


@ti.kernel
def init_grid_velocity(u: ti.template(), X: ti.template()):
    r = DropR
    center = L
    for I in ti.grouped(X):
        x, y, z = (X[I][0], X[I][1], X[I][2])
        if (x - center) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center) ** 2 < r**2:
            u[I] = ti.Vector([0.0, 1.0, 0.0])


@ti.func
def init_pos(pos, now_t):
    return pos


@ti.func
def new_pos(pos, now_t):
    return pos


@ti.func
def new_norm(norm_vector, norm_t):
    return norm_vector


@ti.func
def near_pos(pos):
    r = 24
    center = ti.Vector([L, 56, L])
    res_pos, res_norm_vector = ((pos - center) / (pos - center).norm() * r + center, (pos - center) / (pos - center).norm())
    return (res_pos, res_norm_vector)


@ti.func
def in_solid(pos, now_t):
    old_pos = init_pos(pos, now_t)
    res = False
    if (old_pos[0] - L) ** 2 + (old_pos[1] - 56) ** 2 + (old_pos[2] - L) ** 2 < 24**2:
        res = True
    return res


@ti.kernel
def solid_set_u(boundary_mask: ti.template(), boundary_vel: ti.template(), now_t: float, dx: float):
    boundary_mask.fill(-1.0)
    for i, j, k in boundary_mask:
        pos = ti.Vector([(i + 0.5) * dx, (j + 0.5) * dx, (k + 0.5) * dx])
        if in_solid(pos, now_t):
            boundary_mask[i, j, k] = 1.0
            boundary_vel[i, j, k] = ti.Vector([0.0, 0.0, 0.0])


@ti.kernel
def solid_laden_particle_set(laden_particles_pos: ti.template(), laden_particles_vel: ti.template(), now_t: float):
    for I in ti.grouped(laden_particles_pos):
        pos = laden_particles_pos[I]
        if in_solid(pos, I):
            old_pos = init_pos(pos, now_t)
            old_near_pos, old_norm_vector = near_pos(old_pos)
            new_near_pos = new_pos(old_near_pos, now_t)
            new_norm_vector = new_norm(old_norm_vector, now_t)
            laden_particles_pos[I] = new_near_pos
            laden_particles_vel[I] = laden_particles_vel[I] - new_norm_vector * ti.math.dot(laden_particles_vel[I], new_norm_vector)
