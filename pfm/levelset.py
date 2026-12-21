import taichi as ti
import taichi.math as ts


@ti.data_oriented
class LevelSet:

    def __init__(self, res, dx, triangles, dim=3):
        self.valid = ti.field(int, shape=(res[0], res[1], res[2]))
        self.phi = ti.field(float, shape=(res[0], res[1], res[2]))
        self.phi_temp = ti.field(float, shape=(res[0], res[1], res[2]))
        self.dx = dx
        self.dim = dim
        self.repeat_times = 4
        self.res = res
        self.triangles = triangles

    @ti.func
    def sample(self, data, pos):
        tot = data.shape
        if ti.static(len(data.shape) == 2):
            i, j = (ts.clamp(int(pos[0]), 0, tot[0] - 1), ts.clamp(int(pos[1]), 0, tot[1] - 1))
            ip, jp = (ts.clamp(i + 1, 0, tot[0] - 1), ts.clamp(j + 1, 0, tot[1] - 1))
            s, t = (ts.clamp(pos[0] - i, 0.0, 1.0), ts.clamp(pos[1] - j, 0.0, 1.0))
            return (data[i, j] * (1 - s) + data[ip, j] * s) * (1 - t) + (data[i, jp] * (1 - s) + data[ip, jp] * s) * t
        else:
            i, j, k = (ts.clamp(int(pos[0]), 0, tot[0] - 1), ts.clamp(int(pos[1]), 0, tot[1] - 1), ts.clamp(int(pos[2]), 0, tot[2] - 1))
            ip, jp, kp = (ts.clamp(i + 1, 0, tot[0] - 1), ts.clamp(j + 1, 0, tot[1] - 1), ts.clamp(k + 1, 0, tot[2] - 1))
            s, t, u = (ts.clamp(pos[0] - i, 0.0, 1.0), ts.clamp(pos[1] - j, 0.0, 1.0), ts.clamp(pos[2] - k, 0.0, 1.0))
            return ((data[i, j, k] * (1 - s) + data[ip, j, k] * s) * (1 - t) + (data[i, jp, k] * (1 - s) + data[ip, jp, k] * s) * t) * (1 - u) + (
                (data[i, j, kp] * (1 - s) + data[ip, j, kp] * s) * (1 - t) + (data[i, jp, kp] * (1 - s) + data[ip, jp, kp] * s) * t
            ) * u

    @ti.func
    def point_segment_distance(self, x0: ti.template(), x1: ti.template(), x2: ti.template()):
        dx = x2 - x1
        m2 = ti.math.dot(dx, dx)
        s12 = ti.math.dot(dx, x2 - x0) / m2
        if s12 < 0.0:
            s12 = 0.0
        elif s12 > 1.0:
            s12 = 1.0
        return (x0 - (s12 * x1 + (1 - s12) * x2)).norm()

    @ti.func
    def point_triangle_distance(self, x0: ti.template(), x1: ti.template(), x2: ti.template(), x3: ti.template()):
        result = 0.0
        x13 = x1 - x3
        x23 = x2 - x3
        x03 = x0 - x3
        m13 = ti.math.dot(x13, x13)
        m23 = ti.math.dot(x23, x23)
        d = ti.math.dot(x13, x23)
        invdet = 1.0 / ti.max(m13 * m23 - d * d, 1e-30)
        a = ti.math.dot(x13, x03)
        b = ti.math.dot(x23, x03)
        w23 = invdet * (m23 * a - d * b)
        w31 = invdet * (m13 * b - d * a)
        w12 = 1 - w23 - w31
        if w23 >= 0 and w31 >= 0 and (w12 >= 0):
            result = (x0 - (w23 * x1 + w31 * x2 + w12 * x3)).norm()
        elif w23 > 0:
            result = ti.min(self.point_segment_distance(x0, x1, x2), self.point_segment_distance(x0, x1, x3))
        elif w31 > 0:
            result = ti.min(self.point_segment_distance(x0, x1, x2), self.point_segment_distance(x0, x2, x3))
        else:
            result = ti.min(self.point_segment_distance(x0, x1, x3), self.point_segment_distance(x0, x2, x3))
        return result

    @ti.kernel
    def contact(self, v: ti.template()):
        phi_dim_x, phi_dim_y, phi_dim_z = self.phi.shape
        for I in ti.grouped(self.phi):
            self.valid[I] = -1
            grid_coord = (I + 0.5) * self.dx
            for J in range(self.triangles.shape[0]):
                this_phi = self.point_triangle_distance(grid_coord, v[self.triangles[J][0]], v[self.triangles[J][1]], v[self.triangles[J][2]])
                if self.valid[I] == -1:
                    self.phi[I] = this_phi
                    self.valid[I] = 0
                elif self.phi[I] > this_phi:
                    self.phi[I] = this_phi
        for I in ti.grouped(self.phi):
            if self.phi[I] < self.dx:
                self.valid[I] = -1
                self.phi[I] = -1e20

    @ti.kernel
    def fill_occu1(self, mask: ti.template()):
        for I in ti.grouped(self.phi):
            if self.phi[I] <= 0.0 or (self.phi[I] <= 0.0 and mask[I] == 1):
                mask[I] = 1.0
            else:
                mask[I] = 0.0

    @ti.func
    def update_from_neighbor(self, I):
        nb = ti.Vector.zero(float, self.dim)
        for k in ti.static(range(self.dim)):
            o = ti.Vector.unit(self.dim, k)
            if I[k] == 0 or (I[k] < self.res[k] - 1 and ti.abs(self.phi_temp[I + o]) < ti.abs(self.phi_temp[I - o])):
                nb[k] = ti.abs(self.phi_temp[I + o])
            else:
                nb[k] = ti.abs(self.phi_temp[I - o])
        for i in ti.static(range(self.dim - 1)):
            for j in ti.static(range(self.dim - 1 - i)):
                if nb[j] > nb[j + 1]:
                    nb[j], nb[j + 1] = (nb[j + 1], nb[j])
        d = nb[0] + self.dx
        if d > nb[1]:
            d = 1 / 2 * (nb[0] + nb[1] + ti.sqrt(2 * self.dx**2 - (nb[1] - nb[0]) ** 2))
            if ti.static(self.dim == 3):
                if d > nb[2]:
                    d = (
                        1
                        / 3
                        * (
                            nb[0]
                            + nb[1]
                            + nb[2]
                            + ti.sqrt(ti.max(0, (nb[0] + nb[1] + nb[2]) ** 2 - 3 * (nb[0] ** 2 + nb[1] ** 2 + nb[2] ** 2 - self.dx**2)))
                        )
                    )
        return d

    @ti.func
    def propagate_update(self, I, s):
        if self.valid[I] == -1:
            d = self.update_from_neighbor(I)
            if ti.abs(d) < ti.abs(self.phi_temp[I]):
                self.phi_temp[I] = d * ti.math.sign(self.phi[I])
        return s

    @ti.kernel
    def propagate(self):
        if ti.static(self.dim == 2):
            for t in ti.static(range(self.repeat_times)):
                for i in range(self.res[0]):
                    j = 0
                    while j < self.res[1]:
                        j += self.propagate_update([i, j], 1)
                for i in range(self.res[0]):
                    j = self.res[1] - 1
                    while j >= 0:
                        j += self.propagate_update([i, j], -1)
                for j in range(self.res[1]):
                    i = 0
                    while i < self.res[0]:
                        i += self.propagate_update([i, j], 1)
                for j in range(self.res[1]):
                    i = self.res[0] - 1
                    while i >= 0:
                        i += self.propagate_update(redistance[i, j], -1)
        if ti.static(self.dim == 3):
            for t in ti.static(range(self.repeat_times)):
                for i, j in ti.ndrange(self.res[0], self.res[1]):
                    k = 0
                    while k < self.res[2]:
                        k += self.propagate_update([i, j, k], 1)
                for i, j in ti.ndrange(self.res[0], self.res[1]):
                    k = self.res[2] - 1
                    while k >= 0:
                        k += self.propagate_update([i, j, k], -1)
                for i, k in ti.ndrange(self.res[0], self.res[2]):
                    j = 0
                    while j < self.res[1]:
                        j += self.propagate_update([i, j, k], 1)
                for i, k in ti.ndrange(self.res[0], self.res[2]):
                    j = self.res[1] - 1
                    while j >= 0:
                        j += self.propagate_update([i, j, k], -1)
                for j, k in ti.ndrange(self.res[1], self.res[2]):
                    i = 0
                    while i < self.res[0]:
                        i += self.propagate_update([i, j, k], 1)
                for j, k in ti.ndrange(self.res[1], self.res[2]):
                    i = self.res[0] - 1
                    while i >= 0:
                        i += self.propagate_update([i, j, k], -1)

    @ti.kernel
    def smoothing(self, phi: ti.template(), phi_temp: ti.template()):
        for I in ti.grouped(phi_temp):
            phi_avg = ti.cast(0, float)
            tot = ti.cast(0, int)
            for k in ti.static(range(self.dim)):
                for s in ti.static((-1, 1)):
                    offset = ti.Vector.unit(self.dim, k) * s
                    I1 = I + offset
                    if I1[k] >= 0 and I1[k] < self.res[k]:
                        phi_avg += phi_temp[I1]
                        tot += 1
            phi_avg /= tot
            phi[I] = phi_avg if phi_avg < phi_temp[I] else phi_temp[I]

    def redistance(self, v):
        self.phi.fill(1e20)
        self.contact(v)
        self.phi_temp.copy_from(self.phi)
        self.propagate()
        self.phi.copy_from(self.phi_temp)
        self.smoothing(self.phi, self.phi_temp)
        self.smoothing(self.phi_temp, self.phi)
        self.smoothing(self.phi, self.phi_temp)
