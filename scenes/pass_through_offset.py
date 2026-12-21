"""Two-drop interaction, horizontally offset drops."""

import os
import random

import numpy as np
import taichi as ti

from pfm import params

params.configure(Re=1.25, visualize_dt=2.5)

from pfm.params import *
from pfm.scene_base import *


def init_laden_positions(laden_particle_pos, num):
    particle_num = 0
    laden_particle_pos_np = np.zeros(shape=(num, 3), dtype=float)
    while True:
        r = DropR
        center = L
        x, y, z = (
            random.random() * r * 2 + center + 0.02 * DomainRange - r,
            random.random() * r * 2 + 0.05 * DomainRange,
            random.random() * r * 2 + center - r,
        )
        if (x - 0.02 * DomainRange - center) ** 2 + (y - 0.05 * DomainRange - r) ** 2 + (z - center) ** 2 < r**2:
            laden_particle_pos_np[particle_num, :] = np.array([x, y, z])
            particle_num += 1
        if particle_num >= num // 2:
            break
    while True:
        r = DropR
        center = L
        x, y, z = (random.random() * r * 2 + center - r, random.random() * r * 2 + 0.1 * DomainRange, random.random() * r * 2 + center - r)
        if (x - center) ** 2 + (y - 0.1 * DomainRange - r) ** 2 + (z - center) ** 2 < r**2:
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
