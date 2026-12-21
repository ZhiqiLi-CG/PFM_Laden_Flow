"""Three drops, oblique collision (comparison example)."""

import os
import random

import numpy as np
import taichi as ti

from pfm import params

params.configure(reinit_every=30, reinit_every_grad_m=3, Re=12.0, gravity=0.3, laden_particles_max_num=1500000)

from pfm.params import *
from pfm.scene_base import *


def init_laden_positions(laden_particle_pos, num):
    particle_num = 0
    laden_particle_pos_np = np.zeros(shape=(num, 3), dtype=float)
    rr = 0.11
    while True:
        r = DropR
        center = L
        cx, cy, cz = (
            center + ti.math.cos(3.1415926 / 6) * rr * DomainRange,
            0.05 * DomainRange + r,
            center + ti.math.sin(3.1415926 / 6) * rr * DomainRange,
        )
        x, y, z = (random.random() * r * 2 - r + cx, random.random() * r * 2 - r + cy, random.random() * r * 2 - r + cz)
        if (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 < r**2:
            laden_particle_pos_np[particle_num, :] = np.array([x, y, z])
            particle_num += 1
        if particle_num >= num // 3:
            break
    while True:
        r = DropR
        center = L
        cx, cy, cz = (center, 0.05 * DomainRange + r, center - rr * DomainRange)
        x, y, z = (random.random() * r * 2 - r + cx, random.random() * r * 2 - r + cy, random.random() * r * 2 - r + cz)
        if (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 < r**2:
            laden_particle_pos_np[particle_num, :] = np.array([x, y, z])
            particle_num += 1
        if particle_num >= num // 3 * 2:
            break
    while True:
        r = DropR
        center = L
        cx, cy, cz = (
            center + ti.math.cos(3.1415926 * 5 / 6) * rr * DomainRange,
            0.05 * DomainRange + r,
            center + ti.math.sin(3.1415926 * 5 / 6) * rr * DomainRange,
        )
        x, y, z = (random.random() * r * 2 - r + cx, random.random() * r * 2 - r + cy, random.random() * r * 2 - r + cz)
        if (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 < r**2:
            laden_particle_pos_np[particle_num, :] = np.array([x, y, z])
            particle_num += 1
        if particle_num >= num:
            break
    laden_particle_pos.from_numpy(laden_particle_pos_np)


@ti.kernel
def init_laden_velocity(laden_particle_vel: ti.template(), laden_particle_pos: ti.template(), laden_particle_num: int):
    r = DropR
    center = L
    rr = 0.11
    for I in ti.grouped(laden_particle_vel):
        if I[0] < laden_particle_num:
            pos = laden_particle_pos[I]
            x, y, z = (pos[0], pos[1], pos[2])
            cx1, cy1, cz1 = (
                center + ti.math.cos(3.1415926 / 6) * rr * DomainRange,
                0.05 * DomainRange + r,
                center + ti.math.sin(3.1415926 / 6) * rr * DomainRange,
            )
            cx2, cy2, cz2 = (center, 0.05 * DomainRange + r, center - rr * DomainRange)
            cx3, cy3, cz3 = (
                center + ti.math.cos(3.1415926 * 5 / 6) * rr * DomainRange,
                0.05 * DomainRange + r,
                center + ti.math.sin(3.1415926 * 5 / 6) * rr * DomainRange,
            )
            v1 = ti.Vector([-3.0 * ti.math.cos(3.1415926 / 6), 1.0, -3.0 * ti.math.sin(3.1415926 / 6)])
            v2 = ti.Vector([0.0, 1.0, 3.0])
            v3 = ti.Vector([-3.0 * ti.math.cos(3.1415926 * 5 / 6), 1.0, -3.0 * ti.math.sin(3.1415926 * 5 / 6)])
            if (x - cx1) ** 2 + (y - cy1) ** 2 + (z - cz1) ** 2 < r**2:
                laden_particle_vel[I] = v1
            elif (x - cx2) ** 2 + (y - cy2) ** 2 + (z - cz2) ** 2 < r**2:
                laden_particle_vel[I] = v2
            else:
                laden_particle_vel[I] = v3


@ti.kernel
def init_grid_velocity(u: ti.template(), X: ti.template()):
    r = DropR
    center = L
    rr = 0.11
    for I in ti.grouped(X):
        x, y, z = (X[I][0], X[I][1], X[I][2])
        cx1, cy1, cz1 = (
            center + ti.math.cos(3.1415926 / 6) * rr * DomainRange,
            0.05 * DomainRange + r,
            center + ti.math.sin(3.1415926 / 6) * rr * DomainRange,
        )
        cx2, cy2, cz2 = (center, 0.05 * DomainRange + r, center - rr * DomainRange)
        cx3, cy3, cz3 = (
            center + ti.math.cos(3.1415926 * 5 / 6) * rr * DomainRange,
            0.05 * DomainRange + r,
            center + ti.math.sin(3.1415926 * 5 / 6) * rr * DomainRange,
        )
        v1 = ti.Vector([-3.0 * ti.math.cos(3.1415926 / 6), 1.0, -3.0 * ti.math.sin(3.1415926 / 6)])
        v2 = ti.Vector([0.0, 1.0, 3.0])
        v3 = ti.Vector([-3.0 * ti.math.cos(3.1415926 * 5 / 6), 1.0, -3.0 * ti.math.sin(3.1415926 * 5 / 6)])
        if (x - cx1) ** 2 + (y - cy1) ** 2 + (z - cz1) ** 2 < r**2:
            u[I] = v1
        elif (x - cx2) ** 2 + (y - cy2) ** 2 + (z - cz2) ** 2 < r**2:
            u[I] = v2
        elif (x - cx3) ** 2 + (y - cy3) ** 2 + (z - cz3) ** 2 < r**2:
            u[I] = v3
