"""Default scene hooks.

A scene module (scenes/<name>.py) sets its parameters, does `from pfm.scene_base import *` and then defines the
initial condition (`init_laden_positions`, `init_laden_velocity`, `init_grid_velocity`) and whatever it changes
among the hooks below: solid geometry and motion, sediment behaviour at the walls, inflow.
"""

import os

import numpy as np
import taichi as ti

from .params import *
from .taichi_utils import *

ASSET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")


def setup_solid(boundary_mask, boundary_vel, dx):
    """Called once before the first step (mesh obstacles build their level set here)."""


def solid_set_u(boundary_mask, boundary_vel, now_t, dx):
    """Mark solid cells (mask > 0) and their velocity at time now_t."""
    boundary_mask.fill(-1.0)


def solid_laden_particle_set(laden_particles_pos, laden_particles_vel, now_t):
    """Push sediment particles out of the solid and remove their normal velocity."""


@ti.func
def laden_drag_active(pos):
    """Whether a sediment particle at pos exchanges drag with the fluid."""
    return True


@ti.func
def bottom_wall_velocity(i, k):
    """Normal fluid velocity imposed on the y = 0 wall at face (i, 0, k)."""
    return 0.0


@ti.func
def laden_boundary_velocity(pos, vel, now_dt, dx):
    p = pos
    v = ti.Vector([vel[0], vel[1], vel[2]])
    if p[1] < dx and v[1] < 0:
        v[1] = 0.0
    if p[1] > DomainRange - 3 * dx and v[1] > 0:
        v[1] = 0.0
    if p[0] < 3 * dx and v[0] < 0:
        v[0] = 0.0
    if p[0] > DomainRange_x - 3 * dx and v[0] > 0:
        v[0] = 0.0
    if p[2] < 3 * dx and v[2] < 0:
        v[2] = 0.0
    if p[2] > DomainRange_z - 3 * dx and v[2] > 0:
        v[2] = 0.0
    return v


@ti.func
def laden_boundary_position(pos):
    p = ti.Vector([pos[0], pos[1], pos[2]])
    if p[1] < 0:
        p[1] = 0.0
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


def load_obj(path):
    """Vertices and triangles of a triangle mesh in Wavefront .obj format (coordinates are single precision)."""
    v, f = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                v.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(v) + i for i in idx]
                for k in range(1, len(idx) - 1):
                    f.append([idx[0], idx[k], idx[k + 1]])
    return np.array(v, dtype=np.float32).astype(np.float64), np.array(f, dtype=np.int32)


@ti.func
def move_to_boundary(ls: ti.template(), pos: ti.template(), vel: ti.template(), dx: float, l: int):
    v, N = interp_grad_2(ls, pos, dx, BL_x=0.5, BL_y=0.5, BL_z=0.5)
    N = N / N.norm()
    new_pos = pos
    new_N = N
    for i in range(l):
        offset = 2 * dx / l * i
        new_pos = pos + N * offset
        new_v, new_N = interp_grad_2(ls, new_pos, dx, BL_x=0.5, BL_y=0.5, BL_z=0.5)
        new_N = new_N / new_N.norm()
        if new_v >= 0:
            break
    new_vel = vel - new_N * ti.math.dot(new_N, vel)
    return (new_pos, new_vel)


@ti.kernel
def set_u_solid_by_ls(laden_particles_pos: ti.template(), laden_particles_vel: ti.template(), ls: ti.template(), dx: float):
    """Level-set version of solid_laden_particle_set (mesh obstacles)."""
    for I in ti.grouped(laden_particles_pos):
        v, N = interp_grad_2(ls, laden_particles_pos[I], dx, BL_x=0.5, BL_y=0.5, BL_z=0.5)
        if v < 0:
            new_pos, new_vel = move_to_boundary(ls, laden_particles_pos[I], laden_particles_vel[I], dx, 20)
            laden_particles_pos[I] = new_pos
            laden_particles_vel[I] = new_vel
