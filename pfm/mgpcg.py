import math
import time
from .taichi_utils import *
from .params import *


@ti.data_oriented
class MGPCG:

    def __init__(self, boundary_types, boundary_mask, N, dim=2, base_level=3, real=float):
        self.use_multigrid = True
        self.N = N
        self.n_mg_levels = int(math.log2(min(N))) - base_level + 1
        self.pre_and_post_smoothing = 2
        self.bottom_smoothing = 50
        self.dim = dim
        self.real = real
        self.bm = [boundary_mask] + [ti.field(dtype=ti.i32) for _ in range(self.n_mg_levels - 1)]
        self.r = [ti.field(dtype=self.real) for _ in range(self.n_mg_levels)]
        self.z = [ti.field(dtype=self.real) for _ in range(self.n_mg_levels)]
        self.x = ti.field(dtype=self.real)
        self.p = ti.field(dtype=self.real)
        self.Ap = ti.field(dtype=self.real)
        self.alpha = ti.field(dtype=self.real)
        self.beta = ti.field(dtype=self.real)
        self.sum = ti.field(dtype=self.real)
        self.r_mean = ti.field(dtype=self.real)
        self.num_entries = math.prod(self.N)
        self.den_inverse = ti.field(float, shape=N)
        self.u_div_sum = ti.field(float, shape=())
        self.num_fluid_cells = ti.field(ti.i32, shape=())
        self.viscosity_dt = ti.field(dtype=self.real, shape=())
        indices = ti.ijk if self.dim == 3 else ti.ij
        self.grid = ti.root.pointer(indices, [n // 4 for n in self.N]).dense(indices, 4).place(self.x, self.p, self.Ap)
        for l in range(self.n_mg_levels):
            self.grid = ti.root.pointer(indices, [n // (4 * 2**l) for n in self.N]).dense(indices, 4).place(self.r[l], self.z[l])
        for l in range(1, self.n_mg_levels):
            ti.root.dense(indices, [n // (4 * 2**l) for n in self.N]).dense(indices, 4).place(self.bm[l])
        ti.root.place(self.alpha, self.beta, self.sum, self.r_mean)
        self.boundary_types = boundary_types

    @ti.func
    def init_r(self, I, r_I):
        self.r[0][I] = r_I
        self.z[0][I] = 0
        self.Ap[I] = 0
        self.p[I] = 0
        self.x[I] = 0

    @ti.kernel
    def init(self, r: ti.template(), k: ti.template()):
        for I in ti.grouped(ti.ndrange(*self.N)):
            self.init_r(I, r[I] * k)

    @ti.kernel
    def get_result(self, x: ti.template()):
        for I in ti.grouped(ti.ndrange(*self.N)):
            x[I] = self.x[I]

    @ti.kernel
    def downsample_bm(self, bm_fine: ti.template(), bm_coarse: ti.template()):
        for I in ti.grouped(bm_coarse):
            I2 = I * 2
            all_solid = 1
            range_d = 2 * ti.Vector.one(ti.i32, self.dim)
            for J in ti.grouped(ti.ndrange(*range_d)):
                if bm_fine[I2 + J] <= 0:
                    all_solid = 0
            bm_coarse[I] = all_solid

    @ti.func
    def neighbor_sum(self, x, I, bm):
        dims = x.shape
        ret = ti.cast(0.0, self.real)
        for i in ti.static(range(self.dim)):
            offset = ti.Vector.unit(self.dim, i)
            if I[i] < dims[i] - 1 and bm[I + offset] <= 0:
                ret += x[I + offset]
            if I[i] > 0 and bm[I - offset] <= 0:
                ret += x[I - offset]
        return ret

    @ti.func
    def num_fluid_neighbors(self, x, I, bm):
        dims = x.shape
        num = 2.0 * self.dim
        for i in ti.static(range(self.dim)):
            offset = ti.Vector.unit(self.dim, i)
            if I[i] <= 0 and self.boundary_types[i, 0] == 2:
                num -= 1.0
            elif bm[I - offset] > 0:
                num -= 1.0
            if I[i] >= dims[i] - 1 and self.boundary_types[i, 1] == 2:
                num -= 1.0
            elif bm[I + offset] > 0:
                num -= 1.0
        return num

    @ti.kernel
    def compute_Ap(self):
        for I in ti.grouped(self.Ap):
            if self.bm[0][I] <= 0:
                multiplier = self.num_fluid_neighbors(self.p, I, self.bm[0])
                self.Ap[I] = multiplier * self.p[I] - self.neighbor_sum(self.p, I, self.bm[0])

    @ti.kernel
    def reduce(self, p: ti.template(), q: ti.template()):
        self.sum[None] = 0
        for I in ti.grouped(p):
            if self.bm[0][I] <= 0:
                self.sum[None] += p[I] * q[I]

    @ti.kernel
    def update_x(self):
        for I in ti.grouped(self.p):
            if self.bm[0][I] <= 0:
                self.x[I] += self.alpha[None] * self.p[I]

    @ti.kernel
    def update_r(self):
        for I in ti.grouped(self.p):
            if self.bm[0][I] <= 0:
                self.r[0][I] -= self.alpha[None] * self.Ap[I]

    @ti.kernel
    def update_p(self):
        for I in ti.grouped(self.p):
            if self.bm[0][I] <= 0:
                self.p[I] = self.z[0][I] + self.beta[None] * self.p[I]

    @ti.kernel
    def restrict(self, l: ti.template()):
        for I in ti.grouped(self.r[l]):
            if self.bm[l][I] <= 0:
                multiplier = self.num_fluid_neighbors(self.z[l], I, self.bm[l])
                res = self.r[l][I] - (multiplier * self.z[l][I] - self.neighbor_sum(self.z[l], I, self.bm[l]))
                self.r[l + 1][I // 2] += res * 1.0 / (self.dim - 1.0)

    @ti.kernel
    def prolongate(self, l: ti.template()):
        for I in ti.grouped(self.z[l]):
            self.z[l][I] += self.z[l + 1][I // 2]

    @ti.kernel
    def smooth(self, l: ti.template(), phase: ti.template()):
        for I in ti.grouped(self.r[l]):
            if self.bm[l][I] <= 0 and I.sum() & 1 == phase:
                multiplier = self.num_fluid_neighbors(self.z[l], I, self.bm[l])
                self.z[l][I] = (self.r[l][I] + self.neighbor_sum(self.z[l], I, self.bm[l])) / multiplier

    @ti.kernel
    def recenter(self, r: ti.template()):
        self.r_mean[None] = 0.0
        for I in ti.grouped(r):
            self.r_mean[None] += r[I] / self.num_entries
        for I in ti.grouped(r):
            r[I] -= self.r_mean[None]

    def apply_preconditioner(self):
        self.z[0].fill(0)
        for l in range(self.n_mg_levels - 1):
            for i in range(self.pre_and_post_smoothing):
                self.smooth(l, 0)
                self.smooth(l, 1)
            self.z[l + 1].fill(0)
            self.r[l + 1].fill(0)
            self.restrict(l)
        for i in range(self.bottom_smoothing):
            self.smooth(self.n_mg_levels - 1, 0)
            self.smooth(self.n_mg_levels - 1, 1)
        for l in reversed(range(self.n_mg_levels - 1)):
            self.prolongate(l)
            for i in range(self.pre_and_post_smoothing):
                self.smooth(l, 1)
                self.smooth(l, 0)

    def solve(self, max_iters=-1, eps=1e-12, tol=1e-12, verbose=False):
        for l in range(1, self.n_mg_levels):
            self.downsample_bm(self.bm[l - 1], self.bm[l])
        all_neumann = self.boundary_types.sum() == 2 * 2 * self.dim
        if all_neumann:
            self.recenter(self.r[0])
        if self.use_multigrid:
            self.apply_preconditioner()
        else:
            self.z[0].copy_from(self.r[0])
        self.update_p()
        self.reduce(self.z[0], self.r[0])
        old_zTr = self.sum[None]
        it = 0
        start_t = time.time()
        while max_iters == -1 or it < max_iters:
            self.compute_Ap()
            self.reduce(self.p, self.Ap)
            pAp = self.sum[None]
            self.alpha[None] = old_zTr / (pAp + eps)
            self.update_x()
            self.update_r()
            self.reduce(self.r[0], self.r[0])
            rTr = self.sum[None]
            if verbose:
                pass
            if rTr < tol:
                end_t = time.time()
                return
            if all_neumann:
                self.recenter(self.r[0])
            if self.use_multigrid:
                self.apply_preconditioner()
            else:
                self.z[0].copy_from(self.r[0])
            self.reduce(self.z[0], self.r[0])
            new_zTr = self.sum[None]
            self.beta[None] = new_zTr / (old_zTr + eps)
            self.update_p()
            old_zTr = new_zTr
            it += 1
        end_t = time.time()

    @ti.func
    def neighbor_sum2(self, x, I, bm):
        dims = x.shape
        ret = ti.cast(0.0, self.real)
        dx = DomainRange / dims[1]
        for i in ti.static(range(self.dim)):
            offset = ti.Vector.unit(self.dim, i)
            if I[i] < dims[i] - 1 and bm[I + offset] <= 0:
                rho, tem2 = interp_grad_2(self.den_inverse, (I + offset / 2.0 + 0.5) * (dx * 1.0), dx, BL_x=0.5, BL_y=0.5, BL_z=0.5)
                ret += x[I + offset] * rho
            if I[i] > 0 and bm[I - offset] <= 0:
                rho, tem2 = interp_grad_2(self.den_inverse, (I - offset / 2.0 + 0.5) * (dx * 1.0), dx, BL_x=0.5, BL_y=0.5, BL_z=0.5)
                ret += x[I - offset] * rho
        return ret

    @ti.func
    def num_fluid_neighbors2(self, x, I, bm):
        dims = x.shape
        num = 0.0
        dx = DomainRange / dims[1]
        for i in ti.static(range(self.dim)):
            offset = ti.Vector.unit(self.dim, i)
            if not (I[i] <= 0 and (self.boundary_types[i, 0] == 2 or self.boundary_types[i, 0] == 1)) and (not bm[I - offset] > 0):
                rho, tem2 = interp_grad_2(self.den_inverse, (I - offset / 2.0 + 0.5) * (dx * 1.0), dx, BL_x=0.5, BL_y=0.5, BL_z=0.5)
                num += rho
            if not (I[i] >= dims[i] - 1 and (self.boundary_types[i, 1] == 2 or self.boundary_types[i, 1] == 1)) and (not bm[I + offset] > 0):
                rho, tem2 = interp_grad_2(self.den_inverse, (I + offset / 2.0 + 0.5) * (dx * 1.0), dx, BL_x=0.5, BL_y=0.5, BL_z=0.5)
                num += rho
        return num

    @ti.kernel
    def compute_Ap2(self):
        for I in ti.grouped(self.Ap):
            if self.bm[0][I] <= 0:
                multiplier = self.num_fluid_neighbors2(self.p, I, self.bm[0])
                self.Ap[I] = multiplier * self.p[I] - self.neighbor_sum2(self.p, I, self.bm[0])

    @ti.kernel
    def restrict2(self, l: ti.template()):
        for I in ti.grouped(self.r[l]):
            if self.bm[l][I] <= 0:
                multiplier = self.num_fluid_neighbors2(self.z[l], I, self.bm[l])
                res = self.r[l][I] - (multiplier * self.z[l][I] - self.neighbor_sum2(self.z[l], I, self.bm[l]))
                self.r[l + 1][I // 2] += res * 1.0 / (self.dim - 1.0)

    @ti.kernel
    def smooth2(self, l: ti.template(), phase: ti.template()):
        for I in ti.grouped(self.r[l]):
            if self.bm[l][I] <= 0 and I.sum() & 1 == phase:
                multiplier = self.num_fluid_neighbors2(self.z[l], I, self.bm[l])
                self.z[l][I] = (self.r[l][I] + self.neighbor_sum2(self.z[l], I, self.bm[l])) / multiplier

    def apply_preconditioner2(self):
        self.z[0].fill(0)
        for l in range(self.n_mg_levels - 1):
            for i in range(self.pre_and_post_smoothing):
                self.smooth2(l, 0)
                self.smooth2(l, 1)
            self.z[l + 1].fill(0)
            self.r[l + 1].fill(0)
            self.restrict2(l)
        for i in range(self.bottom_smoothing):
            self.smooth2(self.n_mg_levels - 1, 0)
            self.smooth2(self.n_mg_levels - 1, 1)
        for l in reversed(range(self.n_mg_levels - 1)):
            self.prolongate(l)
            for i in range(self.pre_and_post_smoothing):
                self.smooth2(l, 1)
                self.smooth2(l, 0)

    def solve2(self, max_iters=-1, eps=1e-12, tol=1e-12, verbose=False):
        for l in range(1, self.n_mg_levels):
            self.downsample_bm(self.bm[l - 1], self.bm[l])
        all_neumann = self.boundary_types.sum() == 2 * 2 * self.dim
        if all_neumann:
            self.recenter(self.r[0])
        if self.use_multigrid:
            self.apply_preconditioner2()
        else:
            self.z[0].copy_from(self.r[0])
        self.update_p()
        self.reduce(self.z[0], self.r[0])
        old_zTr = self.sum[None]
        it = 0
        start_t = time.time()
        while max_iters == -1 or it < max_iters:
            self.compute_Ap2()
            self.reduce(self.p, self.Ap)
            pAp = self.sum[None]
            self.alpha[None] = old_zTr / (pAp + eps)
            self.update_x()
            self.update_r()
            self.reduce(self.r[0], self.r[0])
            rTr = self.sum[None]
            if verbose:
                pass
            if rTr < tol:
                end_t = time.time()
                return
            if all_neumann:
                self.recenter(self.r[0])
            if self.use_multigrid:
                self.apply_preconditioner2()
            else:
                self.z[0].copy_from(self.r[0])
            self.reduce(self.z[0], self.r[0])
            new_zTr = self.sum[None]
            self.beta[None] = new_zTr / (old_zTr + eps)
            self.update_p()
            old_zTr = new_zTr
            it += 1
        end_t = time.time()


class MGPCG_3(MGPCG):

    def __init__(self, boundary_types, boundary_mask, boundary_vel, N, base_level=3, real=float):
        super().__init__(boundary_types, boundary_mask, N, dim=3, base_level=base_level, real=real)
        self.u_div = ti.field(float, shape=N)
        self.p = ti.field(float, shape=N)
        self.boundary_types = boundary_types
        self.boundary_mask = boundary_mask
        self.boundary_vel = boundary_vel

    @ti.kernel
    def apply_bc(self, u_x: ti.template(), u_y: ti.template(), u_z: ti.template()):
        u_dim, v_dim, w_dim = u_x.shape
        for i, j, k in u_x:
            if i == 0 and self.boundary_types[0, 0] == 2:
                u_x[i, j, k] = 0
            if i == u_dim - 1 and self.boundary_types[0, 1] == 2:
                u_x[i, j, k] = 0
        u_dim, v_dim, w_dim = u_y.shape
        for i, j, k in u_y:
            if j == 0 and self.boundary_types[1, 0] == 2:
                u_y[i, j, k] = scene.bottom_wall_velocity(i, k)
            if j == v_dim - 1 and self.boundary_types[1, 1] == 2:
                u_y[i, j, k] = 0
        u_dim, v_dim, w_dim = u_z.shape
        for i, j, k in u_z:
            if k == 0 and self.boundary_types[2, 0] == 2:
                u_z[i, j, k] = 0
            if k == w_dim - 1 and self.boundary_types[2, 1] == 2:
                u_z[i, j, k] = 0
        for i, j, k in self.boundary_mask:
            if self.boundary_mask[i, j, k] > 0:
                vel = self.boundary_vel[i, j, k]
                u_x[i, j, k] = vel.x
                u_x[i + 1, j, k] = vel.x
                u_y[i, j, k] = vel.y
                u_y[i, j + 1, k] = vel.y
                u_z[i, j, k] = vel.z
                u_z[i, j, k + 1] = vel.z

    @ti.kernel
    def divergence(self, u_x: ti.template(), u_y: ti.template(), u_z: ti.template()):
        self.u_div_sum[None] *= 0
        self.num_fluid_cells[None] *= 0
        u_dim, v_dim, w_dim = self.u_div.shape
        for i, j, k in self.u_div:
            if self.boundary_mask[i, j, k] <= 0:
                vl = sample(u_x, i, j, k)
                vr = sample(u_x, i + 1, j, k)
                vb = sample(u_y, i, j, k)
                vt = sample(u_y, i, j + 1, k)
                va = sample(u_z, i, j, k)
                vc = sample(u_z, i, j, k + 1)
                self.u_div[i, j, k] = vr - vl + vt - vb + vc - va
                self.u_div_sum[None] += self.u_div[i, j, k]
                self.num_fluid_cells[None] += 1
            else:
                self.u_div[i, j, k] = 0.0

    @ti.kernel
    def subtract_grad_p(self, u_x: ti.template(), u_y: ti.template(), u_z: ti.template()):
        u_dim, v_dim, w_dim = self.p.shape
        for i, j, k in u_x:
            pr = sample(self.p, i, j, k)
            pl = sample(self.p, i - 1, j, k)
            if i - 1 < 0:
                pl = 0
            if i >= u_dim:
                pr = 0
            u_x[i, j, k] -= pr - pl
        for i, j, k in u_y:
            pt = sample(self.p, i, j, k)
            pb = sample(self.p, i, j - 1, k)
            if j - 1 < 0:
                pb = 0
            if j >= v_dim:
                pt = 0
            u_y[i, j, k] -= pt - pb
        for i, j, k in u_z:
            pc = sample(self.p, i, j, k)
            pa = sample(self.p, i, j, k - 1)
            if k - 1 < 0:
                pa = 0
            if k >= w_dim:
                pc = 0
            u_z[i, j, k] -= pc - pa

    def solve_pressure_MGPCG(self, verbose):
        self.init(self.u_div, -1)
        self.solve(max_iters=400, verbose=verbose, tol=1e-12)
        self.get_result(self.p)

    def Poisson(self, u_x, u_y, u_z, now_t, dx, verbose=False):
        scene.solid_set_u(self.boundary_mask, self.boundary_vel, now_t, dx)
        self.apply_bc(u_x, u_y, u_z)
        self.divergence(u_x, u_y, u_z)
        self.solve_pressure_MGPCG(verbose=verbose)
        self.subtract_grad_p(u_x, u_y, u_z)
        self.apply_bc(u_x, u_y, u_z)

    @ti.kernel
    def subtract_grad_dv2(
        self,
        u_x: ti.template(),
        u_y: ti.template(),
        u_z: ti.template(),
        pres_u2: ti.template(),
        pres_x: ti.template(),
        pres_y: ti.template(),
        pres_z: ti.template(),
        dt: float,
    ):
        u_dim, v_dim, w_dim = self.p.shape
        dx = DomainRange / v_dim
        for i, j, k in u_x:
            u2_r = sample(pres_u2, i, j, k)
            u2_l = sample(pres_u2, i - 1, j, k)
            if i - 1 < 0:
                u2_l = 0
            if i >= u_dim:
                u2_r = 0
            u_x[i, j, k] += (u2_r - u2_l) / dx * 0.5 * dt
            pres_x[i, j, k] += (u2_r - u2_l) / dx * 0.5 * dt
        for i, j, k in u_y:
            u2_t = sample(pres_u2, i, j, k)
            u2_b = sample(pres_u2, i, j - 1, k)
            if j - 1 < 0:
                u2_b = 0
            if j >= v_dim:
                u2_t = 0
            u_y[i, j, k] += (u2_t - u2_b) / dx * 0.5 * dt
            pres_y[i, j, k] += (u2_t - u2_b) / dx * 0.5 * dt
        for i, j, k in u_z:
            u2_c = sample(pres_u2, i, j, k)
            u2_a = sample(pres_u2, i, j, k - 1)
            if k - 1 < 0:
                u2_a = 0
            if k >= w_dim:
                u2_c = 0
            u_z[i, j, k] += (u2_c - u2_a) / dx * 0.5 * dt
            pres_z[i, j, k] += (u2_c - u2_a) / dx * 0.5 * dt

    @ti.kernel
    def subtract_grad_p2(
        self,
        u_x: ti.template(),
        u_y: ti.template(),
        u_z: ti.template(),
        pres_x: ti.template(),
        pres_x_no_gradu: ti.template(),
        pres_y: ti.template(),
        pres_y_no_gradu: ti.template(),
        pres_z: ti.template(),
        pres_z_no_gradu: ti.template(),
        dt: float,
    ):
        u_dim, v_dim, w_dim = self.p.shape
        dx = DomainRange / v_dim
        for i, j, k in u_x:
            pr = sample(self.p, i, j, k)
            pl = sample(self.p, i - 1, j, k)
            if i - 1 < 0:
                pl = 0.0
            if i >= u_dim:
                pr = 0.0
            rho, tem2 = interp_grad_2(self.den_inverse, (ti.Vector([i - 0.5, j, k]) + 0.5) * 1.0 / v_dim, dx, BL_x=0.5, BL_y=0.5, BL_z=0.5)
            u_x[i, j, k] -= rho * (pr - pl)
            pres_x[i, j, k] -= rho * (pr - pl)
            pres_x_no_gradu[i, j, k] -= rho * (pr - pl) / dt
        for i, j, k in u_y:
            pt = sample(self.p, i, j, k)
            pb = sample(self.p, i, j - 1, k)
            if j - 1 < 0:
                pb = 0.0
            if j >= v_dim:
                pt = 0.0
            rho, tem2 = interp_grad_2(self.den_inverse, (ti.Vector([i, j - 0.5, k]) + 0.5) * 1.0 / v_dim, dx, BL_x=0.5, BL_y=0.5, BL_z=0.5)
            u_y[i, j, k] -= rho * (pt - pb)
            pres_y[i, j, k] -= rho * (pt - pb)
            pres_y_no_gradu[i, j, k] -= rho * (pt - pb) / dt
        for i, j, k in u_z:
            pc = sample(self.p, i, j, k)
            pa = sample(self.p, i, j, k - 1)
            if k - 1 < 0:
                pa = 0.0
            if k >= w_dim:
                pc = 0.0
            rho, tem2 = interp_grad_2(self.den_inverse, (ti.Vector([i, j, k - 0.5]) + 0.5) * 1.0 / v_dim, dx, BL_x=0.5, BL_y=0.5, BL_z=0.5)
            u_z[i, j, k] -= rho * (pc - pa)
            pres_z[i, j, k] -= rho * (pc - pa)
            pres_z_no_gradu[i, j, k] -= rho * (pc - pa) / dt

    @ti.kernel
    def subtract_grad_p_Bimocq(
        self,
        u_x: ti.template(),
        u_y: ti.template(),
        u_z: ti.template(),
        pres_x: ti.template(),
        pres_y: ti.template(),
        pres_z: ti.template(),
        dt: float,
    ):
        u_dim, v_dim, w_dim = self.p.shape
        dx = DomainRange / v_dim
        for i, j, k in u_x:
            pr = sample(self.p, i, j, k)
            pl = sample(self.p, i - 1, j, k)
            if i - 1 < 0:
                pl = 0.0
            if i >= u_dim:
                pr = 0.0
            rho, tem2 = interp_grad_2(self.den_inverse, (ti.Vector([i - 0.5, j, k]) + 0.5) * 1.0 / v_dim, dx, BL_x=0.5, BL_y=0.5, BL_z=0.5)
            u_x[i, j, k] -= rho * (pr - pl)
            pres_x[i, j, k] -= rho * (pr - pl)
        for i, j, k in u_y:
            pt = sample(self.p, i, j, k)
            pb = sample(self.p, i, j - 1, k)
            if j - 1 < 0:
                pb = 0.0
            if j >= v_dim:
                pt = 0.0
            rho, tem2 = interp_grad_2(self.den_inverse, (ti.Vector([i, j - 0.5, k]) + 0.5) * 1.0 / v_dim, dx, BL_x=0.5, BL_y=0.5, BL_z=0.5)
            u_y[i, j, k] -= rho * (pt - pb)
            pres_y[i, j, k] -= rho * (pt - pb)
        for i, j, k in u_z:
            pc = sample(self.p, i, j, k)
            pa = sample(self.p, i, j, k - 1)
            if k - 1 < 0:
                pa = 0.0
            if k >= w_dim:
                pc = 0.0
            rho, tem2 = interp_grad_2(self.den_inverse, (ti.Vector([i, j, k - 0.5]) + 0.5) * 1.0 / v_dim, dx, BL_x=0.5, BL_y=0.5, BL_z=0.5)
            u_z[i, j, k] -= rho * (pc - pa)
            pres_z[i, j, k] -= rho * (pc - pa)

    def solve_pressure_MGPCG2(self, verbose):
        self.init(self.u_div, -1)
        self.solve2(max_iters=400, verbose=verbose, tol=1e-12)
        self.get_result(self.p)

    def Poisson_Den(
        self,
        u_x,
        u_y,
        u_z,
        prev_u2,
        den_inverse,
        pres_x,
        pres_x_no_gradu,
        pres_y,
        pres_y_no_gradu,
        pres_z,
        pres_z_no_gradu,
        dt,
        now_t,
        dx,
        verbose=False,
    ):
        copy_to(den_inverse, self.den_inverse)
        self.subtract_grad_dv2(u_x, u_y, u_z, prev_u2, pres_x, pres_y, pres_z, dt)
        scene.solid_set_u(self.boundary_mask, self.boundary_vel, now_t, dx)
        self.apply_bc(u_x, u_y, u_z)
        self.divergence(u_x, u_y, u_z)
        self.solve_pressure_MGPCG2(verbose=verbose)
        self.subtract_grad_p2(u_x, u_y, u_z, pres_x, pres_x_no_gradu, pres_y, pres_y_no_gradu, pres_z, pres_z_no_gradu, dt)
        self.apply_bc(u_x, u_y, u_z)

    def Poisson_Den2(
        self,
        u_x,
        u_y,
        u_z,
        prev_u2,
        den_inverse,
        pres_x,
        pres_x_no_gradu,
        pres_y,
        pres_y_no_gradu,
        pres_z,
        pres_z_no_gradu,
        dt,
        now_t,
        dx,
        verbose=False,
    ):
        copy_to(den_inverse, self.den_inverse)
        scene.solid_set_u(self.boundary_mask, self.boundary_vel, now_t, dx)
        self.apply_bc(u_x, u_y, u_z)
        self.divergence(u_x, u_y, u_z)
        self.solve_pressure_MGPCG2(verbose=verbose)
        self.subtract_grad_p2(u_x, u_y, u_z, pres_x, pres_x_no_gradu, pres_y, pres_y_no_gradu, pres_z, pres_z_no_gradu, dt)
        self.apply_bc(u_x, u_y, u_z)

    def Poisson_Bimocq(self, u_x, u_y, u_z, den_inverse, pres_x, pres_y, pres_z, dt, now_t, dx, verbose=False):
        copy_to(den_inverse, self.den_inverse)
        scene.solid_set_u(self.boundary_mask, self.boundary_vel, now_t, dx)
        self.apply_bc(u_x, u_y, u_z)
        self.divergence(u_x, u_y, u_z)
        self.solve_pressure_MGPCG2(verbose=verbose)
        self.subtract_grad_p_Bimocq(u_x, u_y, u_z, pres_x, pres_y, pres_z, dt)
        self.apply_bc(u_x, u_y, u_z)
