"""Time loop shared by all advection methods.

A method module (pfm/methods/*.py) supplies the four stages that differ:
reinit(i), advance(i, j, dt, t), project_first(dt, t) and project_final(dt, t).
"""

import os
import time

import numpy as np

from .sim import *


def write_frame(vtkdir, vort2dir, frame_idx, w_min, w_max):
    get_central_vector(u_x, u_y, u_z, u)
    curl(u, w, dx)
    w_norm = np.linalg.norm(w.to_numpy(), axis=-1)
    P2G_laden_vel(laden_particles_vel, laden_particles_pos, pu_x, pu_y, pu_z, p2g_weight_x, p2g_weight_y, p2g_weight_z, dx, laden_particle_num[None])
    get_central_vector(pu_x, pu_y, pu_z, u)
    pu_norm = np.linalg.norm(u.to_numpy(), axis=-1)
    write_field(w_norm[:, :, res_z // 2], vort2dir, frame_idx, vmin=w_min, vmax=w_max)
    vis_laden_particle(laden_particles_pos, laden_vis, dx, laden_particle_num[None])
    write_w_and_laden(w_norm, pu_norm, laden_vis.to_numpy(), vtkdir, frame_idx)
    write_w_and_laden_particles(laden_particles_pos, vtkdir, frame_idx, laden_particle_num[None])


def run(method, out_dir, total_frames):
    vtkdir = os.path.join(out_dir, "vtks")
    vort2dir = os.path.join(out_dir, "vort_2D")
    os.makedirs(vtkdir, exist_ok=True)
    os.makedirs(vort2dir, exist_ok=True)

    # initial condition
    scene.setup_solid(boundary_mask, boundary_vel, dx)
    laden_particle_num[None] = laden_particles_init_num
    scene.init_laden_positions(laden_particles_pos, laden_particles_init_num)
    scene.init_laden_velocity(laden_particles_vel, laden_particles_pos, laden_particles_init_num)
    scene.init_grid_velocity(u, X)
    split_central_vector(u, u_x, u_y, u_z)
    solver.Poisson(u_x, u_y, u_z, 0.0, dx)
    drag_x.fill(0.0)
    drag_y.fill(0.0)
    drag_z.fill(0.0)
    init_ref_radius(laden_particle_ref_radius, laden_particle_num[None])

    # frame 0: vorticity and the solid mask
    get_central_vector(u_x, u_y, u_z, u)
    curl(u, w, dx)
    w_norm = np.linalg.norm(w.to_numpy(), axis=-1)
    w_max = max(np.abs(w_norm.max()), np.abs(w_norm.min()))
    w_min = -1 * w_max
    write_field(w_norm[:, :, res_z // 2], vort2dir, 0, vmin=w_min, vmax=w_max)
    write_w_and_solid(w_norm, boundary_mask.to_numpy(), vtkdir, 0)

    sub_t = 0.0  # time since the last output frame
    now_t = 0.0
    frame_idx = 0
    last_output_substep = 0
    i = -1
    while frame_idx < total_frames:
        start_time = time.time()
        i += 1
        j = i % reinit_every  # substep since the last flow-map reinitialisation

        calc_max_speed(u_x, u_y, u_z)
        calc_max_particle_speed(laden_particles_vel)
        curr_dt = min(min(CFL * dx / max_speed[None], set_dt), CFL * dx / max_speed2[None])
        if sub_t + curr_dt >= visualize_dt:
            curr_dt = visualize_dt - sub_t
            sub_t = 0.0
            frame_idx += 1
            output_frame = True
        else:
            sub_t += curr_dt
            output_frame = False

        # advection of the fluid velocity (method specific)
        if j == 0:
            method.reinit(i)
        method.advance(i, j, curr_dt, now_t)

        # viscosity, first projection
        get_central_vector(u_x, u_y, u_z, u)
        calculate_viscous_force_kernel(u, tau_div_cx, tau_div_cy, tau_div_cz, tau_div_x, tau_div_y, tau_div_z, dx)
        add_force_field(
            curr_dt, tau_div_x, tau_div_y, tau_div_z, u_x, u_y, u_z, pres_x, pres_y, pres_z, pres_x_no_gradu, pres_y_no_gradu, pres_z_no_gradu
        )
        calculate_pressure_coef(pres_coef)
        method.project_first(curr_dt, now_t)

        # sediment particles: drag, gravity, advection, solid contact; drag back to the fluid
        particle_sand_viscous.fill(0.0)
        update_particles_acc(
            u_x,
            u_y,
            u_z,
            laden_particles_vel,
            laden_particles_pos,
            particle_sand_viscous,
            laden_particles_acc,
            dx,
            curr_dt,
            i,
            laden_particle_num[None],
            high_Re,
        )
        update_particles_velocity(laden_particles_acc, laden_particles_vel, laden_particles_pos, curr_dt, now_t, dx, laden_particle_num[None])
        calculate_velocity_diff(
            u_x, u_y, u_z, laden_particles_vel, laden_particles_vel_diff, laden_particles_pos, dx, laden_particle_num[None], high_Re
        )
        P2G_laden_volume_fraction(laden_particles_pos, laden_volume_fraction, laden_particle_ref_radius, dx, laden_particle_num[None], True)
        laden_particles_back_with_computing_particle(
            drag_x,
            drag_y,
            drag_z,
            u_x,
            u_y,
            u_z,
            laden_particles_vel,
            laden_particles_vel_diff,
            laden_particles_pos,
            laden_particle_ref_radius,
            dx,
            laden_particle_num[None],
            laden_volume_fraction,
        )
        add_force_field(curr_dt, drag_x, drag_y, drag_z, u_x, u_y, u_z, pres_x, pres_y, pres_z, pres_x_no_gradu, pres_y_no_gradu, pres_z_no_gradu)
        update_particles_position(laden_particles_vel, laden_particles_pos, curr_dt, laden_particle_num[None])
        scene.solid_laden_particle_set(laden_particles_pos, laden_particles_vel, now_t)
        calculate_pressure_coef(pres_coef)
        method.project_final(curr_dt, now_t)
        now_t += curr_dt

        print(
            "step %d  t=%.4f  dt=%.4f  max|u|=%.4f  max|v_p|=%.4f  %.2fs"
            % (i, now_t, curr_dt, max_speed[None], max_speed2[None], time.time() - start_time),
            flush=True,
        )
        if output_frame:
            write_frame(vtkdir, vort2dir, frame_idx, w_min, w_max)
            print("[frame %d] written after %d substeps" % (frame_idx, i - last_output_substep), flush=True)
            last_output_substep = i
