"""Experimental two-terminal FP64 replay with a single incident lead."""

import numpy as np

from .cuda_graph import _ChainReplay, _Replay
from .quadtree import _ILL_PIV_LIMIT_FP64
from .scan import Scan


def _probabilities(flux):
    """Check independent reflected and transmitted powers before using unitarity."""
    reflected, transmitted = flux[:, 0], flux[:, 1]
    total = transmitted.sum(axis=1)
    residual = reflected + transmitted - 1.0
    if (not np.isfinite(flux).all() or np.any(abs(residual) > 1e-8)
            or np.any(abs(residual.sum(axis=1)) > 1e-8 * np.maximum(1., total))):
        raise ArithmeticError("Unstable one-way reduction or nonconserving scattering")
    # Unitarity of a two-lead S gives T01 = T10 even in a magnetic field.
    # Scan reports N_i - R_ii on the diagonal, so all four entries are T.
    return np.broadcast_to(total[:, None, None], (len(total), 2, 2)).copy()


class _OneWay:
    def _prepare(self, plan, energy, batch, cp):
        prepared = super()._prepare(plan, energy, batch, cp)
        _, w, counts, sizes, _ = prepared
        if len(sizes) != 2 or min(counts[0]) <= 0:
            raise NotImplementedError("Need one open sector per lead")

        # Keep the incoming lead first in both the solve and the projection.
        left, right = map(int, counts[0])
        n = min(left, right)
        if right < left:
            w = cp.concatenate((w[:, :, left:], w[:, :, :left]), axis=2)
        self.rhs = cp.broadcast_to(w[:, :, :n], (batch, w.shape[1], n))
        self.adjoint = cp.ascontiguousarray(cp.broadcast_to(
            w.conj().transpose(0, 2, 1), (batch, left + right, w.shape[1])))
        # i S = W^dagger G W + i I. Only the reflection block has an identity.
        self.shift = 1j * cp.eye(left + right, n, dtype=complex)
        return prepared

    def _finish(self, cp, ends, bad):
        pivot = cp.empty(len(ends), dtype=cp.float64)
        x = self.blas.solve(-ends - self.sigma, self.rhs, self.flag, piv_out=pivot)
        a = self.blas.gemm(self.adjoint, x)
        power = cp.abs(a + self.shift) ** 2
        n = self.rhs.shape[-1]
        flux = cp.stack((power[:, :n].sum(axis=1), power[:, n:].sum(axis=1)), axis=1)
        # Include reduction and LU failures in the same host transfer as flux.
        invalid = (bad | (self.flag[0] != 0) | ~cp.isfinite(pivot)
                   | (pivot < _ILL_PIV_LIMIT_FP64))
        return cp.where(invalid[:, None, None], np.nan, flux)

    def run(self, delta):
        with self.stream:
            self.delta.set(delta)
            self.graph.launch(self.stream)
            flux = self.output.get()
        return _probabilities(flux)


class _OneWayChain(_OneWay, _ChainReplay):
    pass


class _OneWayTree(_OneWay, _Replay):
    pass


def make(plan, energy, batch, budget):
    """Build from graph_plan.plan_tree's selected plan at its reference point."""
    if (not plan.hermitian or len(plan.interfaces) != 2
            or any(s is not None and len(s) != 1 for s in plan.sectors)):
        raise NotImplementedError("Need two Hermitian leads with one sector each")
    try:
        chain = Scan(plan.system, compile=True)._prepare_chain(plan.reference)
    except NotImplementedError:
        chain = None
    if chain is not None and chain._hermitian:
        # Prefer compact strips. Highly padded slices (e.g. a wide overhang)
        # waste cubic work, and dense edge storage can exceed the replay pool.
        width, edges = chain._chain_width, chain._chain_edges
        dense_bytes = batch * edges * 4 * width**2 * np.dtype(complex).itemsize
        if (width * (edges + 1) <= 2 * plan.n_orbitals and 3 * dense_bytes <= budget):
            try:
                return _OneWayChain(chain, energy, batch, budget)
            except NotImplementedError:
                pass
    return _OneWayTree(plan, energy, batch, budget)
