"""Simulation parameters.

`DEFAULTS` holds the values shared by the paper's 3D examples; a scene module calls `configure(...)` with the
values it changes, and `run.py --set KEY=VALUE` overrides both. After `configure` the values are plain module
globals, so the solver modules read them with `from .params import *` (they must be imported afterwards).
"""

DEFAULTS = dict(
    # grid: the sediment settles along +y; the domain is DomainRange long in y and dx = DomainRange / res_y
    dim=3,
    res_x=128,
    res_y=256,
    res_z=128,
    DomainRange=256.0,
    # flow-map particles
    particles_per_cell=8,
    total_particles_num_ratio=1,
    cell_max_particle_num_ratio=1.6,
    reinit_every=12,  # substeps between flow-map reinitialisations
    reinit_every_grad_m=1,
    # time stepping
    CFL=0.5,
    set_dt=1e10,  # upper bound of the substep
    visualize_dt=1e1,  # simulated time between two output frames
    # physics (non-dimensional)
    Re=10.0,
    St=6.6e-5,
    density_ratio=2.0 / 3,
    gravity=1,
    epiral_radius_ratio=35,
    high_Re=False,
    # sediment particle clusters
    laden_particles_max_num=1000000,
    laden_radius=0.01,
    compute_laden_radius=0.01,
    max_laden_volume_fraction=0.9,
    # initial conditions
    DropR=3.0,  # drop radius
    layer_thick=1.0,  # thickness of the sediment layer (Rayleigh-Taylor example)
)

scene = None  # the active scene module, set by run.py before the solver is imported
cli_overrides = {}


def configure(**scene_values):
    unknown = [k for k in list(scene_values) + list(cli_overrides) if k not in DEFAULTS]
    if unknown:
        raise KeyError("unknown parameter(s): %s" % ", ".join(unknown))
    values = dict(DEFAULTS)
    values.update(scene_values)
    values.update(cli_overrides)
    g = globals()
    g.update(values)
    g["DomainRange_x"] = values["DomainRange"] / values["res_y"] * values["res_x"]
    g["DomainRange_y"] = values["DomainRange"]
    g["DomainRange_z"] = values["DomainRange"] / values["res_y"] * values["res_z"]
    g["L"] = values["DomainRange"] / values["res_y"] * values["res_x"] / 2  # half width of the domain
    g["laden_particles_init_num"] = values["laden_particles_max_num"]
    g["current"] = values


configure()
