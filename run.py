"""Particle-Laden Fluid on Flow Maps -- run one example.

python run.py --scene torus_breakup --set Re=5.5
python run.py --scene two_drop_oblique --method bimocq --frames 170
"""

import argparse
import ast
import importlib
import json
import os
import random

import numpy as np
import taichi as ti

SCENES = sorted(
    f[:-3] for f in os.listdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scenes")) if f.endswith(".py") and not f.startswith("_")
)
METHODS = {"pfm": 20, "apic": 20, "bimocq": 30, "flowmap": 30, "semi_lagrangian": 30}  # name -> GPU memory pool (GB)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True, choices=SCENES)
    parser.add_argument(
        "--method", default="pfm", choices=list(METHODS), help="pfm is the paper's method, the others are the baselines it is compared with"
    )
    parser.add_argument("--frames", type=int, default=170, help="number of output frames")
    parser.add_argument("--out", default=None, help="output directory (default: logs/<scene>_<method>)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random initial sediment positions")
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE", help="override parameters of pfm/params.py, e.g. --set Re=5 gravity=0.3"
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    ti.init(arch=ti.cuda, device_memory_GB=METHODS[args.method], debug=False)

    from pfm import params

    for item in args.set:
        key, value = item.split("=", 1)
        params.cli_overrides[key] = ast.literal_eval(value)
    params.scene = importlib.import_module("scenes." + args.scene)  # configures the parameters
    method = importlib.import_module("pfm.methods." + args.method)  # allocates the fields
    from pfm import driver

    out_dir = args.out or os.path.join("logs", "%s_%s" % (args.scene, args.method))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "params.json"), "w") as fh:
        json.dump(dict(scene=args.scene, method=args.method, seed=args.seed, frames=args.frames, **params.current), fh, indent=1)
    driver.run(method, out_dir, args.frames)


if __name__ == "__main__":
    main()
