"""Rayleigh-Taylor instability of a thin sediment layer."""

import os
import random

import numpy as np
import taichi as ti

from pfm import params

params.configure(visualize_dt=7.5, Re=3.0, St=6.6e-07, gravity=40, laden_particles_max_num=4000000)

from pfm.params import *
from pfm.scene_base import *


def init_laden_positions(laden_particle_pos, num):
    particle_num = 0
    laden_particle_pos_np = np.zeros(shape=(num, 3), dtype=float)
    while True:
        lt = layer_thick
        x, y, z = (random.random() * 2 * L, random.random() * lt + 10, random.random() * 2 * L)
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
