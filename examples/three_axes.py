"""Bias, field and chemical-potential sweep on a disordered superconducting wire.

Run from the project root on the configured CUDA host with
PYTHONPATH=. ./run.sh examples/three_axes.py --mu-count 90 --output map.npz
"""
import argparse
from pathlib import Path

import numpy as np
import kwantgpu as kwant
from majorana import make_wire


def sweep(mu_count=9):
    # The ordinary onsite callback contains the nonlinear self-energy.
    wire = make_wire(physical=True)
    scan = kwant.Scan(wire, compile=True, check_hermiticity=False)
    bias_axis = np.array([-.24, -.15, -.01, 0., .01, .15, .24])
    field_axis = np.linspace(0., 2.9, 9)
    mu_axis = np.linspace(0., .6, mu_count)
    bias, field, mu = np.meshgrid(bias_axis, field_axis, mu_axis, indexing="ij")
    points = [dict(mu=m, field=b, bias=e) for m, b, e in zip(mu.flat, field.flat, bias.flat)]
    t = scan.transmissions(bias.ravel(), params=points)
    # Sector order is left electron, left hole, right electron, right hole.
    # Diagonal entries already include the incident channel count minus reflection.
    g = np.stack([t[:, 0, 0] + t[:, 1, 0], t[:, 2, 0] - t[:, 3, 0],
                  t[:, 2, 2] + t[:, 3, 2], t[:, 0, 2] - t[:, 1, 2]], axis=1)
    g = g.reshape(*bias.shape, 4)
    print(g.shape, scan.stats)
    return dict(bias_meV=bias_axis, field_T=field_axis, mu_meV=mu_axis,
                labels=np.array(["G_LL", "G_RL", "G_RR", "G_LR"]), G_e2_over_h=g)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mu-count", type=int, default=9)
    parser.add_argument("--output", type=Path, help="Optional new .npz file")
    args = parser.parse_args()
    if args.mu_count < 1:
        parser.error("--mu-count must be positive")
    if args.output and args.output.exists():
        parser.error("Output file already exists")
    result = sweep(args.mu_count)
    if args.output:
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, **result)
        print(f"Saved {args.output}")
