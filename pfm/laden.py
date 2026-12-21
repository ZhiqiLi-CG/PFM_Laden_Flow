from .params import *
from .taichi_utils import *
from .mgpcg import *
from .init_utils import *
from .io_utils import *


@ti.func
def fluid_viscous_cal(u_center, i, j, k, dx):
    tem_x = (
        (
            sample(u_center, i + 1, j, k)[0]
            + sample(u_center, i - 1, j, k)[0]
            + sample(u_center, i, j + 1, k)[0]
            + sample(u_center, i, j - 1, k)[0]
            + sample(u_center, i, j, k + 1)[0]
            + sample(u_center, i, j, k - 1)[0]
            - 6 * sample(u_center, i, j, k)[0]
        )
        / dx
        / dx
    )
    tem_y = (
        (
            sample(u_center, i + 1, j, k)[1]
            + sample(u_center, i - 1, j, k)[1]
            + sample(u_center, i, j + 1, k)[1]
            + sample(u_center, i, j - 1, k)[1]
            + sample(u_center, i, j, k + 1)[1]
            + sample(u_center, i, j, k - 1)[1]
            - 6 * sample(u_center, i, j, k)[1]
        )
        / dx
        / dx
    )
    tem_z = (
        (
            sample(u_center, i + 1, j, k)[2]
            + sample(u_center, i - 1, j, k)[2]
            + sample(u_center, i, j + 1, k)[2]
            + sample(u_center, i, j - 1, k)[2]
            + sample(u_center, i, j, k + 1)[2]
            + sample(u_center, i, j, k - 1)[2]
            - 6 * sample(u_center, i, j, k)[2]
        )
        / dx
        / dx
    )
    return (tem_x, tem_y, tem_z)


@ti.kernel
def calculate_viscous_force_kernel(
    u_center: ti.template(),
    tau_Dm_div_cx: ti.template(),
    tau_Dm_div_cy: ti.template(),
    tau_Dm_div_cz: ti.template(),
    tau_Dm_div_x: ti.template(),
    tau_Dm_div_y: ti.template(),
    tau_Dm_div_z: ti.template(),
    dx: float,
):
    tau_Dm_div_cx.fill(0.0)
    tau_Dm_div_cy.fill(0.0)
    tau_Dm_div_cz.fill(0.0)
    for i, j, k in tau_Dm_div_cx:
        tem1, tem2, tem3 = fluid_viscous_cal(u_center, i, j, k, dx)
        tau_Dm_div_cx[i, j, k] += tem1 * 1.0 / Re
        tau_Dm_div_cy[i, j, k] += tem2 * 1.0 / Re
        tau_Dm_div_cz[i, j, k] += tem3 * 1.0 / Re
    for i, j, k in tau_Dm_div_x:
        tau_Dm_div_x[i, j, k] = (sample(tau_Dm_div_cx, i - 1, j, k) + sample(tau_Dm_div_cx, i, j, k)) / 2
    for i, j, k in tau_Dm_div_y:
        tau_Dm_div_y[i, j, k] = (sample(tau_Dm_div_cy, i, j - 1, k) + sample(tau_Dm_div_cy, i, j, k)) / 2
    for i, j, k in tau_Dm_div_z:
        tau_Dm_div_z[i, j, k] = (sample(tau_Dm_div_cz, i, j, k - 1) + sample(tau_Dm_div_cz, i, j, k)) / 2


@ti.kernel
def laden_particles_back_with_computing_particle(
    drag_x: ti.template(),
    drag_y: ti.template(),
    drag_z: ti.template(),
    u_x: ti.template(),
    u_y: ti.template(),
    u_z: ti.template(),
    laden_particles_vel: ti.template(),
    laden_particles_vel_diff: ti.template(),
    laden_particles_pos: ti.template(),
    laden_particle_ref_radius: ti.template(),
    dx: float,
    laden_particle_num: int,
    laden_volume_fraction: ti.template(),
):
    drag_x.fill(0.0)
    drag_y.fill(0.0)
    drag_z.fill(0.0)
    for I in ti.grouped(laden_particles_pos):
        if I[0] < laden_particle_num:
            if (
                laden_particles_pos[I][0] < 3 * dx
                or laden_particles_pos[I][1] < 3 * dx
                or laden_particles_pos[I][2] < 3 * dx
                or (laden_particles_pos[I][0] > DomainRange_x - 3 * dx)
                or (laden_particles_pos[I][1] > DomainRange_y - 3 * dx)
                or (laden_particles_pos[I][2] > DomainRange_z - 3 * dx)
            ):
                pass
            else:
                pos = laden_particles_pos[I] / dx
                base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
                for offset in ti.static(ti.grouped(ti.ndrange(*((-1, 3),) * dim))):
                    face_id = base_face_id + offset
                    if 0 <= face_id[0] <= res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] < res_z):
                        weight = N_2(pos[0] - face_id[0]) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                        drag_x[face_id] += laden_particles_vel_diff[I][0] * weight * laden_particle_ref_radius[I] ** 3 / laden_radius**3
                base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 2))
                for offset in ti.static(ti.grouped(ti.ndrange(*((-1, 3),) * dim))):
                    face_id = base_face_id + offset
                    if 0 <= face_id[0] < res_x and 0 <= face_id[1] <= res_y and (0 <= face_id[2] < res_z):
                        weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1]) * N_2(pos[2] - face_id[2] - 0.5)
                        drag_y[face_id] += laden_particles_vel_diff[I][1] * weight * laden_particle_ref_radius[I] ** 3 / laden_radius**3
                base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1))
                for offset in ti.static(ti.grouped(ti.ndrange(*((-1, 3),) * dim))):
                    face_id = base_face_id + offset
                    if 0 <= face_id[0] < res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] <= res_z):
                        weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2])
                        drag_z[face_id] += laden_particles_vel_diff[I][2] * weight * laden_particle_ref_radius[I] ** 3 / laden_radius**3


@ti.kernel
def calculate_velocity_diff(
    u_x: ti.template(),
    u_y: ti.template(),
    u_z: ti.template(),
    laden_particles_vel: ti.template(),
    laden_particles_vel_diff: ti.template(),
    laden_particles_pos: ti.template(),
    dx: float,
    laden_particle_num: int,
    high_Re: bool,
):
    epiral_ratio = 1.0 / epiral_radius_ratio**3
    for I in ti.grouped(laden_particles_vel_diff):
        if I[0] < laden_particle_num and scene.laden_drag_active(laden_particles_pos[I]):
            k = 1.0 / St * density_ratio * epiral_ratio
            particle_ux, grad_u_x_p = interp_grad_2(u_x, laden_particles_pos[I], dx, BL_x=0, BL_y=0.5, BL_z=0.5)
            particle_uy, grad_u_y_p = interp_grad_2(u_y, laden_particles_pos[I], dx, BL_x=0.5, BL_y=0, BL_z=0.5)
            particle_uz, grad_u_z_p = interp_grad_2(u_z, laden_particles_pos[I], dx, BL_x=0.5, BL_y=0.5, BL_z=0)
            if high_Re:
                laden_particles_vel_diff[I] = (
                    k
                    * (laden_particles_vel[I] - ti.Vector([particle_ux, particle_uy, particle_uz]))
                    * (laden_particles_vel[I] - ti.Vector([particle_ux, particle_uy, particle_uz])).norm()
                )
            else:
                laden_particles_vel_diff[I] = k * (laden_particles_vel[I] - ti.Vector([particle_ux, particle_uy, particle_uz]))


@ti.kernel
def update_particles_acc(
    u_x: ti.template(),
    u_y: ti.template(),
    u_z: ti.template(),
    laden_particles_vel: ti.template(),
    laden_particles_pos: ti.template(),
    particle_sand_viscous: ti.template(),
    laden_particles_acc: ti.template(),
    dx: float,
    curr_dt: float,
    index: int,
    laden_particle_num: int,
    high_Re: bool,
):
    laden_particles_acc.fill(0.0)
    for I in ti.grouped(laden_particles_acc):
        if I[0] < laden_particle_num:
            k = 1 / St
            particle_ux, grad_u_x_p = interp_grad_2(u_x, laden_particles_pos[I], dx, BL_x=0, BL_y=0.5, BL_z=0.5)
            particle_uy, grad_u_y_p = interp_grad_2(u_y, laden_particles_pos[I], dx, BL_x=0.5, BL_y=0, BL_z=0.5)
            particle_uz, grad_u_z_p = interp_grad_2(u_z, laden_particles_pos[I], dx, BL_x=0.5, BL_y=0.5, BL_z=0)
            laden_particles_acc[I] += particle_sand_viscous[I]
            laden_particles_acc[I] += ti.Vector([0.0, gravity, 0.0])
            if high_Re:
                laden_particles_acc[I] -= (
                    k
                    * (laden_particles_vel[I] - ti.Vector([particle_ux, particle_uy, particle_uz]))
                    * (laden_particles_vel[I] - ti.Vector([particle_ux, particle_uy, particle_uz])).norm()
                )
            else:
                laden_particles_acc[I] -= k * (laden_particles_vel[I] - ti.Vector([particle_ux, particle_uy, particle_uz]))
                laden_particles_acc[I] /= 1 + k * curr_dt


@ti.kernel
def update_particles_velocity(
    laden_particles_acc: ti.template(),
    laden_particles_vel: ti.template(),
    laden_particles_pos: ti.template(),
    curr_dt: float,
    now_dt: float,
    dx: float,
    laden_particle_num: int,
):
    for I in ti.grouped(laden_particles_vel):
        if I[0] < laden_particle_num:
            laden_particles_vel[I] += laden_particles_acc[I] * curr_dt
            laden_particles_vel[I] = scene.laden_boundary_velocity(laden_particles_pos[I], laden_particles_vel[I], now_dt, dx)


@ti.kernel
def update_particles_position(laden_particles_vel: ti.template(), laden_particles_pos: ti.template(), curr_dt: float, laden_particle_num: int):
    for I in ti.grouped(laden_particles_pos):
        if I[0] < laden_particle_num:
            laden_particles_pos[I] += laden_particles_vel[I] * curr_dt
            laden_particles_pos[I] = scene.laden_boundary_position(laden_particles_pos[I])


@ti.kernel
def vis_laden_particle(laden_particles_pos: ti.template(), laden_vis: ti.template(), dx: float, laden_particle_num: int):
    laden_vis.fill(0.0)
    for I in ti.grouped(laden_particles_pos):
        if I[0] < laden_particle_num:
            pos = laden_particles_pos[I] / dx
            base_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 2) - 0.5 * ti.Vector.unit(dim, 1))
            for offset in ti.static(ti.grouped(ti.ndrange(*((-1, 2),) * dim))):
                center_id = base_id + offset
                if 0 <= center_id[0] < res_x and 0 <= center_id[1] < res_y and (0 <= center_id[2] < res_z):
                    weight = N_2(pos[0] - center_id[0] - 0.5) * N_2(pos[1] - center_id[1] - 0.5) * N_2(pos[2] - center_id[2] - 0.5)
                    laden_vis[center_id] += weight


@ti.kernel
def P2G_laden_volume_fraction(
    laden_particles_pos: ti.template(),
    laden_volume_fraction: ti.template(),
    laden_particle_ref_radius: ti.template(),
    dx: float,
    laden_particle_num: int,
    clamp: bool,
):
    laden_volume_fraction.fill(0.0)
    for i in laden_particles_pos:
        if i < laden_particle_num:
            base_cell_id = int(laden_particles_pos[i] / dx)
            pos = laden_particles_pos[i] / dx
            base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
            for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
                face_id = base_face_id + offset
                if 0 <= face_id[0] < res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] < res_z):
                    weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                    laden_volume_fraction[face_id] += weight / dx**3 * ti.math.pi * 4.0 / 3 * laden_particle_ref_radius[i] ** 3
    for I in ti.grouped(laden_volume_fraction):
        if clamp:
            laden_volume_fraction[I] = ti.min(laden_volume_fraction[I], max_laden_volume_fraction)


@ti.kernel
def P2G_laden_vel(
    laden_particles_vel: ti.template(),
    laden_particles_pos: ti.template(),
    u_x: ti.template(),
    u_y: ti.template(),
    u_z: ti.template(),
    p2g_weight_x: ti.template(),
    p2g_weight_y: ti.template(),
    p2g_weight_z: ti.template(),
    dx: float,
    laden_particle_num: int,
):
    u_x.fill(0.0)
    u_y.fill(0.0)
    u_z.fill(0.0)
    p2g_weight_x.fill(0.0)
    p2g_weight_y.fill(0.0)
    p2g_weight_z.fill(0.0)
    div_r = 1.0
    for i in laden_particles_vel:
        if i < laden_particle_num:
            base_cell_id = int(laden_particles_pos[i] / dx)
            pv = laden_particles_vel[i]
            pos = laden_particles_pos[i] / dx
            base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
            for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
                face_id = base_face_id + offset
                if 0 <= face_id[0] <= res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] < res_z):
                    weight = N_2((pos[0] - face_id[0]) / div_r) * N_2((pos[1] - face_id[1] - 0.5) / div_r) * N_2((pos[2] - face_id[2] - 0.5) / div_r)
                    p2g_weight_x[face_id] += weight
                    u_x[face_id] += pv[0] * weight
            base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 2))
            for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
                face_id = base_face_id + offset
                if 0 <= face_id[0] < res_x and 0 <= face_id[1] <= res_y and (0 <= face_id[2] < res_z):
                    weight = N_2((pos[0] - face_id[0] - 0.5) / div_r) * N_2((pos[1] - face_id[1]) / div_r) * N_2((pos[2] - face_id[2] - 0.5) / div_r)
                    p2g_weight_y[face_id] += weight
                    u_y[face_id] += pv[1] * weight
            base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1))
            for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
                face_id = base_face_id + offset
                if 0 <= face_id[0] < res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] <= res_z):
                    weight = N_2((pos[0] - face_id[0] - 0.5) / div_r) * N_2((pos[1] - face_id[1] - 0.5) / div_r) * N_2((pos[2] - face_id[2]) / div_r)
                    p2g_weight_z[face_id] += weight
                    u_z[face_id] += pv[2] * weight
    for I in ti.grouped(p2g_weight_x):
        if p2g_weight_x[I] > 0:
            u_x[I] /= p2g_weight_x[I]
    for I in ti.grouped(p2g_weight_y):
        if p2g_weight_y[I] > 0:
            u_y[I] /= p2g_weight_y[I]
    for I in ti.grouped(p2g_weight_z):
        if p2g_weight_z[I] > 0:
            u_z[I] /= p2g_weight_z[I]


@ti.kernel
def init_ref_radius(laden_particle_ref_radius: ti.template(), laden_particle_num: int):
    for I in ti.grouped(laden_particle_ref_radius):
        if I[0] < laden_particle_num:
            laden_particle_ref_radius[I] = compute_laden_radius
