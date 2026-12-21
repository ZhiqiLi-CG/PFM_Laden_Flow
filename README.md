# Particle-Laden Fluid on Flow Maps

Code for the paper

> **Particle-Laden Fluid on Flow Maps**
> Zhiqi Li, Duowen Chen, Candong Lin, Jinyuan Liu, Bo Zhu.
> ACM Transactions on Graphics (SIGGRAPH Asia 2024).
> [arXiv:2409.06246](https://arxiv.org/abs/2409.06246) · [project page](https://pearseven.github.io/LadenFlowProject/) · [video](https://www.youtube.com/watch?v=JzozR1t-sIE)

The paper simulates ink-like particle-laden flow: a dilute sediment phase, carried by Lagrangian particle
clusters, settles in an incompressible fluid and drags it along. The fluid is advanced with particle flow maps
(PFM), which keep the vortical structures created by the sediment (tori, filaments, ring reconnections) alive
for a long time. This repository contains the solver, the four fluid solvers it is compared with (APIC, BiMocq,
grid flow map, semi-Lagrangian), and one scene file for each 3D example of the paper.

## Install

A CUDA GPU with at least 32 GB of memory is required (the solver runs on Taichi's CUDA backend). Tested with
Python 3.10 and the package versions pinned in `requirements.txt`.

```
git clone https://github.com/ZhiqiLi-CG/PFM_Laden_Flow.git
cd PFM_Laden_Flow
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The meshes of the two mesh examples are in `assets/`; nothing else has to be downloaded.

## Quick start

```
python run.py --scene torus_breakup --frames 20
```

writes 20 frames to `logs/torus_breakup_pfm/`. The first substep compiles the Taichi kernels, which takes a
few minutes.

## Examples

```
python run.py --scene SCENE [--method METHOD] [--frames N] [--out DIR] [--seed S] [--set KEY=VALUE ...]
```

- `--method`: `pfm` (default, the paper's method) or one of the baselines `apic`, `bimocq`, `flowmap`,
  `semi_lagrangian`.
- `--frames`: number of output frames (default 170).
- `--out`: output directory (default `logs/<scene>_<method>/`).
- `--seed`: seed of the random initial sediment positions (default 0).
- `--set`: overrides a parameter of `pfm/params.py`, for example `--set Re=5.5`.

All examples run on a 128 x 256 x 128 grid with 8 flow-map particles per cell.

| Paper example | Figure | Command |
|---|---|---|
| Dripping | Fig. 3 | `python run.py --scene dripping --frames 540` |
| Ink torus breakup | Fig. 4 | `python run.py --scene torus_breakup --frames 300` |
| Ink torus breakup under different Re | Fig. 5 | `python run.py --scene torus_breakup --frames 340 --set Re=5.5` (also `Re=6`, `6.5`, `7`, `10`) |
| Nine ink drops passing a porous obstacle | Fig. 6 | `python run.py --scene porous --frames 1200` |
| One ink drop passing a sphere | Fig. 7 | `python run.py --scene sphere --frames 1200` |
| Chopstick stirring ink | Fig. 8 | `python run.py --scene stirring --frames 600` |
| Ink dropping onto an armadillo | Fig. 9 | `python run.py --scene armadillo --frames 1000` |
| Ink dropping onto a hollow cat | Fig. 10 | `python run.py --scene hollow_cat --frames 1000` |
| Pass-through of two drops, vertically aligned | Fig. 11 | `python run.py --scene pass_through_vertical --frames 400` |
| Pass-through of two drops, horizontally offset | Fig. 11 | `python run.py --scene pass_through_offset --frames 400` |
| Two-drop interaction | Fig. 13 | `python run.py --scene two_drop_high_re --frames 560` |
| Rayleigh-Taylor instability | Fig. 14 | `python run.py --scene rt_instability --frames 440` |
| Oblique collision of two drops | Fig. 15 | `python run.py --scene two_drop_oblique --frames 500 --method pfm` |
| Oblique collision of three drops | Fig. 15 | `python run.py --scene three_drop_oblique --frames 460 --method pfm` |
| Ink torus breakup comparison | Fig. 16 | `python run.py --scene torus_breakup_comparison --frames 420 --method pfm` |

For the comparison figures (Fig. 15 and Fig. 16) run the same command once per method.

## Output

- `vtks/field_NNN.vtu`: positions of the sediment particle clusters of frame `NNN`, in grid units (the domain
  is 128 x 256 x 128 and the sediment settles along +y).
- `vtks/field_NNN.vti`: grid fields of frame `NNN`: `vorticity` (magnitude), `pvelocity` (magnitude of the
  sediment velocity) and `sediment` (sediment concentration). `field_000.vti` holds the initial vorticity and
  the obstacle mask `solid`.
- `vort_2D/NNN.jpg`: vorticity on the middle slice, as a quick look.
- `params.json`: the parameters of the run.

The `.vtu` and `.vti` sequences open directly in ParaView (File > Open, select the `field_..vtu` group) and
in Houdini.

## Parameters

`pfm/params.py` holds the defaults (`Re = 10`, `St = 6.6e-5`, `gravity = 1`, 10^6 sediment particle clusters,
one output frame every 10 time units); each scene file in `scenes/` sets the values it changes on its first
lines:

| Scene | Re | St | gravity | Sediment clusters | Time units per frame |
|---|---|---|---|---|---|
| `torus_breakup`, `two_drop_high_re`, `stirring`, `sphere` | 10 | 6.6e-5 | 1 | 1.0e6 | 10 |
| `torus_breakup_comparison` | 5 | 6.6e-5 | 1 | 1.0e6 | 5 |
| `pass_through_vertical`, `pass_through_offset` | 1.25 | 6.6e-5 | 1 | 1.0e6 | 2.5 |
| `two_drop_oblique` | 10 | 6.6e-5 | 0.3 | 1.0e6 | 10 |
| `three_drop_oblique` | 12 | 6.6e-5 | 0.3 | 1.5e6 | 10 |
| `rt_instability` | 3 | 6.6e-7 | 40 | 4.0e6 | 7.5 |
| `porous` | 10 | 6.6e-5 | 1 | 3.0e6 | 10 |
| `dripping` | 10 | 6.6e-5 | 1 | 4.0e6 | 10 |
| `armadillo` | 10 | 6.6e-5 | 1 | 4.0e6 | 10 |
| `hollow_cat` | 10 | 6.6e-5 | 0.3 | 4.0e6 | 10 |

The nozzle of `dripping`, `armadillo` and `hollow_cat` injects ink at velocity 0.1 for 100 time units, once
every 1000 time units in `dripping` and once every 2000 time units in the other two.

`Re` is the inverse of the non-dimensional viscosity. The drops have radius 3 and unit initial velocity, so the
Reynolds number quoted in the paper is three times this value: the paper's Re = 16.5, 18, 19.5, 21, 30 of
Fig. 5 are `Re=5.5, 6, 6.5, 7, 10`, and Re = 15 of Fig. 16 is `Re=5`.

## Layout

```
run.py                 command line entry
pfm/params.py          default parameters
pfm/sim.py             fields and kernels shared by all methods (projection, sediment coupling, viscosity)
pfm/driver.py          time loop
pfm/methods/           one file per fluid solver: pfm, apic, bimocq, flowmap, semi_lagrangian
pfm/laden.py           sediment particle clusters and their drag coupling
pfm/mgpcg.py           multigrid-preconditioned conjugate gradient Poisson solver
pfm/levelset.py        level set of a triangle mesh (mesh examples)
scenes/                one file per example: parameters, initial condition, obstacle
assets/                armadillo and hollow-cat meshes
```

## Citation

```
@article{li2024particle,
  title     = {Particle-Laden Fluid on Flow Maps},
  author    = {Li, Zhiqi and Chen, Duowen and Lin, Candong and Liu, Jinyuan and Zhu, Bo},
  journal   = {ACM Transactions on Graphics (TOG)},
  volume    = {43},
  number    = {6},
  year      = {2024},
  publisher = {ACM}
}
```
