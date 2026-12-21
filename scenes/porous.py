"""Ink passing a porous obstacle."""

import os
import random

import numpy as np
import taichi as ti

from pfm import params

params.configure(laden_particles_max_num=3000000)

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
        if particle_num >= num / 9.0:
            break
    while True:
        r = DropR
        center = L
        x, y, z = (
            random.random() * r * 2 + center - r,
            random.random() * r * 2 + 0.05 * DomainRange,
            random.random() * r * 2 + center - r - L * 2 / 3.0,
        )
        if (x - center) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center + L * 2 / 3.0) ** 2 < r**2:
            laden_particle_pos_np[particle_num, :] = np.array([x, y, z])
            particle_num += 1
        if particle_num >= num * 2 / 9.0:
            break
    while True:
        r = DropR
        center = L
        x, y, z = (
            random.random() * r * 2 + center - r,
            random.random() * r * 2 + 0.05 * DomainRange,
            random.random() * r * 2 + center - r + L * 2 / 3.0,
        )
        if (x - center) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center - L * 2 / 3.0) ** 2 < r**2:
            laden_particle_pos_np[particle_num, :] = np.array([x, y, z])
            particle_num += 1
        if particle_num >= num * 3 / 9.0:
            break
    while True:
        r = DropR
        center = L
        x, y, z = (
            random.random() * r * 2 + center - r - L * 2 / 3.0,
            random.random() * r * 2 + 0.05 * DomainRange,
            random.random() * r * 2 + center - r,
        )
        if (x - center + L * 2 / 3.0) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center) ** 2 < r**2:
            laden_particle_pos_np[particle_num, :] = np.array([x, y, z])
            particle_num += 1
        if particle_num >= num * 4 / 9.0:
            break
    while True:
        r = DropR
        center = L
        x, y, z = (
            random.random() * r * 2 + center - r - L * 2 / 3.0,
            random.random() * r * 2 + 0.05 * DomainRange,
            random.random() * r * 2 + center - r - L * 2 / 3.0,
        )
        if (x - center + L * 2 / 3.0) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center + L * 2 / 3.0) ** 2 < r**2:
            laden_particle_pos_np[particle_num, :] = np.array([x, y, z])
            particle_num += 1
        if particle_num >= num * 5 / 9.0:
            break
    while True:
        r = DropR
        center = L
        x, y, z = (
            random.random() * r * 2 + center - r - L * 2 / 3.0,
            random.random() * r * 2 + 0.05 * DomainRange,
            random.random() * r * 2 + center - r + L * 2 / 3.0,
        )
        if (x - center + L * 2 / 3.0) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center - L * 2 / 3.0) ** 2 < r**2:
            laden_particle_pos_np[particle_num, :] = np.array([x, y, z])
            particle_num += 1
        if particle_num >= num * 6 / 9.0:
            break
    while True:
        r = DropR
        center = L
        x, y, z = (
            random.random() * r * 2 + center - r + L * 2 / 3.0,
            random.random() * r * 2 + 0.05 * DomainRange,
            random.random() * r * 2 + center - r,
        )
        if (x - center - L * 2 / 3.0) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center) ** 2 < r**2:
            laden_particle_pos_np[particle_num, :] = np.array([x, y, z])
            particle_num += 1
        if particle_num >= num * 7 / 9.0:
            break
    while True:
        r = DropR
        center = L
        x, y, z = (
            random.random() * r * 2 + center - r + L * 2 / 3.0,
            random.random() * r * 2 + 0.05 * DomainRange,
            random.random() * r * 2 + center - r - L * 2 / 3.0,
        )
        if (x - center - L * 2 / 3.0) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center + L * 2 / 3.0) ** 2 < r**2:
            laden_particle_pos_np[particle_num, :] = np.array([x, y, z])
            particle_num += 1
        if particle_num >= num * 8 / 9.0:
            break
    while True:
        r = DropR
        center = L
        x, y, z = (
            random.random() * r * 2 + center - r + L * 2 / 3.0,
            random.random() * r * 2 + 0.05 * DomainRange,
            random.random() * r * 2 + center - r + L * 2 / 3.0,
        )
        if (x - center - L * 2 / 3.0) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center - L * 2 / 3.0) ** 2 < r**2:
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
    for I in ti.grouped(X):
        x, y, z = (X[I][0], X[I][1], X[I][2])
        center = L
        if (x - center) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center) ** 2 < r**2:
            u[I] = ti.Vector([0.0, 1.0, 0.0])
        center = L
        if (x - center) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center + L * 2 / 3.0) ** 2 < r**2:
            u[I] = ti.Vector([0.0, 1.0, 0.0])
        center = L
        if (x - center) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center - L * 2 / 3.0) ** 2 < r**2:
            u[I] = ti.Vector([0.0, 1.0, 0.0])
        center = L
        if (x - center - L * 2 / 3.0) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center) ** 2 < r**2:
            u[I] = ti.Vector([0.0, 1.0, 0.0])
        center = L
        if (x - center - L * 2 / 3.0) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center + L * 2 / 3.0) ** 2 < r**2:
            u[I] = ti.Vector([0.0, 1.0, 0.0])
        center = L
        if (x - center - L * 2 / 3.0) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center - L * 2 / 3.0) ** 2 < r**2:
            u[I] = ti.Vector([0.0, 1.0, 0.0])
        center = L
        if (x - center + L * 2 / 3.0) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center) ** 2 < r**2:
            u[I] = ti.Vector([0.0, 1.0, 0.0])
        center = L
        if (x - center + L * 2 / 3.0) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center + L * 2 / 3.0) ** 2 < r**2:
            u[I] = ti.Vector([0.0, 1.0, 0.0])
        center = L
        if (x - center + L * 2 / 3.0) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center - L * 2 / 3.0) ** 2 < r**2:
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
    hr = 3
    l1, l2, l3, l4 = (56, 200, 96, 120)
    res = False
    x, y, z = (pos[0], pos[1], pos[2])
    W = 2 * L
    res_pos = ti.Vector([0.0, 0.0, 0.0])
    res_norm_vector = ti.Vector([0.0, 0.0, 0.0])
    near_dist = 1000
    for i in range(16):
        c1 = ti.Vector([l1, W / 16 * (i + 0.5)])
        c2 = ti.Vector([W / 16 * (i + 0.5), l2])
        c3 = ti.Vector([l3, W / 16 * (i + 0.5)])
        pos_2D1 = ti.Vector([y, z])
        pos_2D2 = ti.Vector([x, y])
        if (pos_2D1 - c1).norm() < near_dist:
            near_dist = (pos_2D1 - c1).norm()
            tem = ti.Vector([0, y - c1[0], z - c1[1]])
            tem = tem / tem.norm()
            res_pos = ti.Vector([x, 0, 0]) + tem * hr + ti.Vector([0.0, c1[0], c1[1]])
            res_norm_vector = tem
    return (res_pos, res_norm_vector)


@ti.func
def in_solid(pos, now_t):
    hr = 3
    l1, l2, l3, l4 = (56, 200, 96, 120)
    old_pos = init_pos(pos, now_t)
    res = False
    x, y, z = (old_pos[0], old_pos[1], old_pos[2])
    W = 2 * L
    for i in range(16):
        c1 = ti.Vector([l1, W / 16 * (i + 0.5)])
        c2 = ti.Vector([W / 16 * (i + 0.5), l2])
        c3 = ti.Vector([l3, W / 16 * (i + 0.5)])
        pos_2D1 = ti.Vector([y, z])
        pos_2D2 = ti.Vector([x, y])
        if (pos_2D1 - c1).norm() < hr:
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
