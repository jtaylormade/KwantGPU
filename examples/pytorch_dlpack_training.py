"""Generate disordered Majorana nanowire batches for PyTorch training.

Each row of ``onsite_deltas`` is one virtual device: a smooth Gaussian
disorder realization (meV, ``TAU_Z`` matrix structure) added to the interior
sites of a single finalized Kwant Majorana wire.  ``Scan.batch_devices``
evaluates the whole batch in one call, and with ``out="dlpack"`` on a CUDA
backend the sector-resolved transmissions (shape ``(B, 4, 4)``: two leads x
electron/hole conservation sectors) arrive on the GPU with no host copy, so
``torch.from_dlpack`` wraps them zero-copy for training.

Run from the repository root:

    # GPU, zero-copy into a CUDA tensor (needs PyTorch + the CUDA stack):
    ./run.sh examples/pytorch_dlpack_training.py --batch 512

    # CPU smoke test (no GPU, no PyTorch required; NumPy fallback):
    .env/bin/python examples/pytorch_dlpack_training.py --cpu --batch 16
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import majorana

ENERGY = 0.0  # meV; zero-bias conductance


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--batch", type=int, default=64, help="virtual devices")
    p.add_argument("--length", type=int, default=60, help="wire sites (n)")
    p.add_argument("--disorder", type=float, default=1.0,
                   help="per-device delta RMS in meV")
    p.add_argument("--correlation-nm", type=float, default=30.0)
    p.add_argument("--mu", type=float, default=0.0, help="chemical potential, meV")
    p.add_argument("--vz", type=float, default=0.8, help="Zeeman energy, meV")
    p.add_argument("--seed", type=int, default=20261219)
    p.add_argument("--precision", default="float64",
                   choices=("float64", "float32", "mixed", "auto_fp64"),
                   help="'mixed'/'auto_fp64' suit 1:64 FP64 workstation GPUs")
    p.add_argument("--cpu", action="store_true",
                   help="force the CPU/NumPy backend (smoke-test mode)")
    p.add_argument("--check", action="store_true",
                   help="compare a zero-delta batch against transmissions()")
    return p.parse_args(argv)


def make_deltas(args, interior):
    """One correlated-disorder realization per virtual device."""
    rows = []
    for b in range(args.batch):
        full = majorana.correlated_disorder(
            args.length, disorder=args.disorder,
            correlation_nm=args.correlation_nm, seed=args.seed + b)
        rows.append(full[2:args.length - 2])  # interior sites only
    deltas = np.asarray(rows, dtype=np.float64)
    assert deltas.shape == (args.batch, len(interior))
    return deltas


def to_torch(raw, *, use_cuda_torch):
    """Wrap a batch_devices result as a tensor, GPU DLPack when possible."""
    import torch

    if use_cuda_torch and not isinstance(raw, np.ndarray):
        # CuPy array from out="dlpack": zero-copy producer->consumer handoff.
        return torch.from_dlpack(raw)
    return torch.from_numpy(np.ascontiguousarray(raw))


def main(argv=None):
    args = parse_args(argv)
    if args.batch < 1:
        raise ValueError("--batch must be >= 1")
    if args.cpu:
        os.environ["KWANTGPU_BACKEND"] = "cpu"

    import kwantgpu as kwant

    wire = majorana.make_wire(n=args.length, disorder=1.0, seed=42)
    interior = np.array(
        [i for i, s in enumerate(wire.sites) if 2 <= s.tag[0] < args.length - 2],
        dtype=np.intp)
    point = majorana.point(mu=args.mu, vz=args.vz, energy=ENERGY)
    deltas = make_deltas(args, interior)

    # The retarded self-energy (eta term) makes the onsite non-Hermitian.
    scan = kwant.Scan(wire, affine=True, check_hermiticity=False,
                      precision=args.precision)

    torch = None
    try:
        import torch as _torch
        torch = _torch
    except ImportError:
        print("PyTorch not installed: returning the NumPy batch only.")

    use_cuda_torch = bool(
        torch is not None and not args.cpu and torch.cuda.is_available())
    if args.cpu or torch is None:
        raw = scan.batch_devices(
            ENERGY, params=point, onsite_deltas=deltas, sites=interior,
            matrix_term=majorana.TAU_Z, out="numpy")
        kind = "numpy (CPU fallback)"
    else:
        raw = scan.batch_devices(
            ENERGY, params=point, onsite_deltas=deltas, sites=interior,
            matrix_term=majorana.TAU_Z, out="dlpack")
        kind = "dlpack"
        if isinstance(raw, np.ndarray):  # no CUDA stack: kwantgpu fell back
            kind = "numpy (no CUDA backend)"
            use_cuda_torch = False

    if torch is not None:
        tensor = to_torch(raw, use_cuda_torch=use_cuda_torch)
        print(f"tensor: shape={tuple(tensor.shape)} dtype={tensor.dtype} "
              f"device={tensor.device} via={kind}")
        result = tensor.detach()
        print(f"mean transmission: {result.float().mean().item():.6f}")
    else:
        result = np.asarray(raw)
        print(f"array: shape={result.shape} dtype={result.dtype} via={kind}")
        print(f"mean transmission: {result.mean():.6f}")

    # Sectors are (lead, electron/hole block): rows/cols 0,1 = left e,h and
    # 2,3 = right e,h.  Charge conductances add the Andreev (hole) channel:
    #   G_LL = T_ee^diag + T_he,  G_RL = T_ee - T_he  (see majorana.conductance)
    t = np.asarray(result.detach().cpu()) if torch is not None else result
    if t.shape == (args.batch, 4, 4):
        g_ll = t[:, 0, 0] + t[:, 1, 0]
        g_rl = t[:, 2, 0] - t[:, 3, 0]
        print(f"G_LL (e^2/h): min={g_ll.min():.4f} "
              f"mean={g_ll.mean():.4f} max={g_ll.max():.4f}")
        print(f"G_RL (e^2/h): min={g_rl.min():.4f} "
              f"mean={g_rl.mean():.4f} max={g_rl.max():.4f}")
    assert np.isfinite(t).all(), "non-finite transmissions"
    print("scan stats:", {k: scan.stats.get(k) for k in
                           ("backend", "precision", "delta_mode", "devices")})

    if args.check:
        zero = np.zeros((1, len(interior)))
        got = scan.batch_devices(
            ENERGY, params=point, onsite_deltas=zero, sites=interior,
            matrix_term=majorana.TAU_Z, out="numpy")
        ref = scan.transmissions(ENERGY, params=[point])
        atol = 1e-3 if args.precision == "float32" else 1e-8
        np.testing.assert_allclose(got[0], ref[0], rtol=0.0, atol=atol)
        print(f"check: zero-delta batch_devices == transmissions (atol={atol:g})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
