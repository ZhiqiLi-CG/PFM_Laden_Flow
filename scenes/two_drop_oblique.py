"""Two drops, oblique collision (comparison example)."""

import os
import random

import numpy as np
import taichi as ti

from pfm import params

params.configure(gravity=0.3)

from pfm.params import *
from pfm.scene_base import *


def init_laden_positions(laden_particle_pos, num):
    particle_num = 0
    laden_particle_pos_np = np.zeros(shape=(num, 3), dtype=float)
    while True:
        r = DropR
        center = L
        x, y, z = (
            random.random() * r * 2 + center - r + 0.1 * DomainRange,
            random.random() * r * 2 + 0.05 * DomainRange,
            random.random() * r * 2 + center - r + 0.1 * DomainRange,
        )
        if (x - center - 0.1 * DomainRange) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center - 0.1 * DomainRange) ** 2 < r**2:
            laden_particle_pos_np[particle_num, :] = np.array([x, y, z])
            particle_num += 1
        if particle_num >= num // 2:
            break
    while True:
        r = DropR
        center = L
        x, y, z = (
            random.random() * r * 2 + center - r - 0.1 * DomainRange,
            random.random() * r * 2 + 0.05 * DomainRange,
            random.random() * r * 2 + center - r - 0.1 * DomainRange,
        )
        if (x - center + 0.1 * DomainRange) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center + 0.1 * DomainRange) ** 2 < r**2:
            laden_particle_pos_np[particle_num, :] = np.array([x, y, z])
            particle_num += 1
        if particle_num >= num:
            break
    laden_particle_pos.from_numpy(laden_particle_pos_np)


@ti.kernel
def init_laden_velocity(laden_particle_vel: ti.template(), laden_particle_pos: ti.template(), laden_particle_num: int):
    r = DropR
    center = L
    for I in ti.grouped(laden_particle_vel):
        if I[0] < laden_particle_num:
            pos = laden_particle_pos[I]
            x, y, z = (pos[0], pos[1], pos[2])
            if (x - center - 0.1 * DomainRange) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center - 0.1 * DomainRange) ** 2 < r**2:
                laden_particle_vel[I] = ti.Vector([-3.0, 1.0, -3.0])
            else:
                laden_particle_vel[I] = ti.Vector([3.0, 1.0, 3.0])


@ti.kernel
def init_grid_velocity(u: ti.template(), X: ti.template()):
    r = DropR
    center = L
    for I in ti.grouped(X):
        x, y, z = (X[I][0], X[I][1], X[I][2])
        if (x - center - 0.1 * DomainRange) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center - 0.1 * DomainRange) ** 2 < r**2:
            u[I] = ti.Vector([-3.0, 1.0, -3.0])
        elif (x - center + 0.1 * DomainRange) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center + 0.1 * DomainRange) ** 2 < r**2:
            u[I] = ti.Vector([3.0, 1.0, 3.0])
