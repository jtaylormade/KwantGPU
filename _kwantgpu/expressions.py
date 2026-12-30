"""Trace Kwant callbacks into scalar weights or batches of sparse entries."""
import copy
from collections import defaultdict

import kwant
import numpy as np
from scipy import sparse


def real_input(value):
    return (type(value) in (float, int) or isinstance(value, (np.floating, np.integer)))


def point_key(point):
    """Snapshot safe parameters. Arbitrary Python objects disable reuse."""
    items = []
    for name, value in sorted(point.items()):
        kind = type(value)
        if kind is np.ndarray and value.dtype.kind in "biufc":
            if value.dtype.kind in "fc" and not np.isfinite(value).all():
                raise ValueError(f"Nonfinite parameter {name!r}")
            # Reuse the same snapshot across cached energies.
            data = value.base
            if type(data) is not bytes or len(data) != value.nbytes or not value.flags.c_contiguous:
                data = value.tobytes()
            value = value.shape, value.dtype, data
        elif not (real_input(value) or value is None or kind in (str, bytes, bool, complex)
                  or isinstance(value, (np.bool_, np.complexfloating))):
            return None
        items.append((name, kind, value))
    return tuple(items)


def same_value(a, b):
    return a is b or (type(a) is type(b) and
                      (real_input(a) or type(a) in (str, bytes, complex, bool)) and a == b)


def same_point(a, b):
    return a is b or (a.keys() == b.keys() and all(same_value(v, b[k]) for k, v in a.items()))


def lead_key(point, names):
    if not names:
        return ()
    # Scan holds shared values fixed for the lifetime of this cache.
    return tuple((type(v), v if real_input(v) else id(v))
                 for v in (point[k] for k in names))


class Unsupported(ValueError):
    """A callback cannot be represented by this expression compiler."""


_UFUNCS = frozenset((
    np.add, np.subtract, np.multiply, np.true_divide, np.power, np.square,
    np.negative, np.positive, np.absolute, np.conjugate, np.sqrt, np.exp,
    np.expm1, np.log, np.log1p, np.sin, np.cos, np.tan, np.sinh, np.cosh,
    np.tanh, np.arcsin, np.arccos, np.arctan, np.arctan2, np.maximum,
    np.minimum, np.greater, np.less, np.greater_equal, np.less_equal,
    np.equal, np.not_equal, np.sign,
))
_REAL = {"real", "imag", "absolute", "greater", "less", "greater_equal",
         "less_equal", "equal", "not_equal"}
# Tiny parameter vectors are launch-bound on the GPU; evaluate their expression
# graph on the host and transfer one contiguous block instead.
_HOST_EVAL_WORK = 2_000_000


class _Scalar(np.lib.mixins.NDArrayOperatorsMixin):
    """A scalar in a shared expression graph, never a numerical probe."""

    def __init__(self, graph, index):
        self.graph = graph
        self.index = index

    def __bool__(self):
        raise Unsupported("parameter-dependent Python branch")

    def __repr__(self):
        raise Unsupported("converting a parameter to a string")

    def __array_ufunc__(self, ufunc, method, *args, **kwargs):
        if ufunc not in _UFUNCS or method != "__call__" or kwargs:
            raise Unsupported(f"unsupported operation {ufunc.__name__}")
        if isinstance(args[0], np.ndarray) or len(args) == 2 and isinstance(args[1], np.ndarray):
            # Distribute scalar operations over fixed matrices, preserving
            # symbolic entries without ever casting a parameter to float.
            arrays = (np.asarray(a, dtype=object) for a in args)
            def apply(*items):
                if any(isinstance(x, _Scalar) for x in items):
                    return self.graph.operation(ufunc.__name__, *items)
                return ufunc(*items)
            result = np.frompyfunc(apply, len(args), 1)(*arrays)
            return result.view(_Symbols) if isinstance(result, np.ndarray) else result
        return self.graph.operation(ufunc.__name__, *args)

    def __array_function__(self, func, types, args, kwargs):
        if func in (np.real, np.imag, np.where) and not kwargs:
            if func is np.where and len(args) != 3:
                raise Unsupported("expected a three-argument np.where")
            return self.graph.operation(func.__name__, *args)
        raise Unsupported(f"unsupported operation {func.__name__}")

    @property
    def real(self):
        return self.graph.operation("real", self)

    @property
    def imag(self):
        return self.graph.operation("imag", self)

    def conjugate(self):
        return np.conjugate(self)


# NumPy dispatches unary functions on object arrays to scalar methods.
for _op in _UFUNCS:
    if _op.nin == 1 and not hasattr(_Scalar, _op.__name__):
        setattr(_Scalar, _op.__name__, lambda self, op=_op: op(self))


class _Symbols(np.ndarray):
    # Object arrays otherwise return the objects themselves and zero.
    @property
    def real(self):
        return np.frompyfunc(lambda x: x.real, 1, 1)(self)

    @property
    def imag(self):
        return np.frompyfunc(lambda x: x.imag, 1, 1)(self)


class _Graph:
    """Intern equal subexpressions across callbacks, sites and matrix entries."""

    def __init__(self):
        self.nodes = []
        self.complex = []
        self.ids = {}

    def node(self, key, op, args, complex_value):
        if key not in self.ids:
            if len(self.nodes) >= 1_048_576:
                raise Unsupported("expression graph too large")
            self.ids[key] = len(self.nodes)
            self.nodes.append((op, args))
            self.complex.append(complex_value)
        return self.ids[key]

    def parameter(self, name):
        return _Scalar(self, self.node(("input", name), "input", name, False))

    def index(self, x):
        if isinstance(x, _Scalar):
            return x.index
        if isinstance(x, np.generic):
            x = x.item()
        if type(x) not in (float, int, complex, bool):
            raise Unsupported("expected a scalar or fixed numerical matrix")
        # Preserve signed zero and complex dtype at branch cuts.
        key = (type(x), repr(x))
        return self.node(key, "constant", x, isinstance(x, complex))

    def operation(self, op, *args):
        if len(args) == 2:
            i, j = self.index(args[0]), self.index(args[1])
            ids = i, j
            complex_value = op not in _REAL and (self.complex[i] or self.complex[j])
        else:
            ids = tuple(self.index(a) for a in args)
            complex_value = op not in _REAL and any(self.complex[j] for j in ids)
        return _Scalar(self, self.node((op, ids), op, ids, complex_value))

    def split(self, index, scale=1.):
        """Collect fixed multipliers outside nonlinear functions."""
        op, args = self.nodes[index]
        if op == "constant":
            yield None, args*scale
        elif op in ("add", "subtract"):
            yield from self.split(args[0], scale)
            yield from self.split(args[1], scale if op == "add" else -scale)
        elif op in ("negative", "positive"):
            yield from self.split(args[0], -scale if op == "negative" else scale)
        elif op == "multiply" and self.nodes[args[0]][0] == "constant":
            yield from self.split(args[1], scale*self.nodes[args[0]][1])
        elif op == "multiply" and self.nodes[args[1]][0] == "constant":
            yield from self.split(args[0], scale*self.nodes[args[1]][1])
        else:
            yield index, scale


class Program:
    """A topologically ordered program on NumPy or CuPy parameter vectors."""

    def __init__(self, graph, columns):
        self.columns = tuple(columns)
        live = {j for j, _ in self.columns}
        for i in reversed(range(len(graph.nodes))):
            op, args = graph.nodes[i]
            if i in live and op not in ("constant", "input"):
                live.update(args)
        self.code = [(i, *graph.nodes[i]) for i in sorted(live)]
        self.inputs = [name for _, op, name in self.code if op == "input"]

    def evaluate_host(self, points):
        """Evaluate the expression graph with NumPy on the host."""
        env = {}
        if self.inputs:
            data = np.asarray([[p[k] for k in self.inputs] for p in points], dtype=float)
            inputs = dict(zip(self.inputs, data.T))
        for i, op, args in self.code:
            if op == "input":
                env[i] = inputs[args]
            elif op == "constant":
                env[i] = args
            elif op in ("real", "imag"):
                env[i] = getattr(env[args[0]], op)
            else:
                env[i] = getattr(np, op)(*(env[j] for j in args))
        if not self.columns:
            return np.empty((len(points), 0), float)
        values = np.stack([getattr(env[j], part) for j, part in self.columns], axis=1)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite compiled Hamiltonian coefficients")
        return values

    def preferred_host(self, points, xp):
        return (xp is not np
                and len(points) * max(1, len(self.code)) <= _HOST_EVAL_WORK)

    def evaluate(self, points, xp):
        if self.preferred_host(points, xp):
            return xp.asarray(self.evaluate_host(points))
        env = {}
        if self.inputs:
            data = xp.asarray([[p[k] for k in self.inputs] for p in points], dtype=float)
            inputs = dict(zip(self.inputs, data.T))
        for i, op, args in self.code:
            if op == "input":
                env[i] = inputs[args]
            elif op == "constant":
                env[i] = args
            elif op in ("real", "imag"):
                env[i] = getattr(env[args[0]], op)
            else:
                env[i] = getattr(xp, op)(*(env[j] for j in args))
        if not self.columns:
            return xp.empty((len(points), 0), float)
        values = xp.stack([getattr(env[j], part) for j, part in self.columns], axis=1)
        if not bool(xp.isfinite(values).all()):
            raise ValueError("Nonfinite compiled Hamiltonian coefficients")
        return values


def trace(system, h, offsets, reference, check):
    """Extract H = H0 + sum_j f_j(params) H_j from a finalized Builder."""
    if type(system) not in (kwant.builder.FiniteSystem, kwant.builder.InfiniteSystem) or any(
            k in vars(system) for k in ("hamiltonian", "hamiltonian_submatrix")):
        raise Unsupported("custom Hamiltonian")
    graph = _Graph()
    symbols = {k: graph.parameter(k) if real_input(reference[k]) else reference[k]
               for k in sorted(system.parameters)}
    base = h.tolil()
    entries = defaultdict(list)

    def block(i, j):
        r, stop = offsets[i:i+2]
        c, end = offsets[j:j+2]
        try:
            value = system.hamiltonian(i, j, params=symbols)
        except kwant.UserCodeError as exc:
            cause = exc.__cause__
            raise Unsupported(str(cause) or "callback rejected symbolic parameters") from exc
        arr = np.atleast_2d(np.asarray(value, dtype=object))
        if arr.shape != (stop-r, end-c):
            raise Unsupported("inconsistent symbolic block shape")
        const = np.zeros(arr.shape, complex)
        for (a, b), v in np.ndenumerate(arr):
            for k, factor in graph.split(graph.index(v)):
                if k is None:
                    const[a, b] += factor
                    continue
                if not factor:
                    continue
                # A Hermitian reverse hopping conjugates the coefficient as
                # well as its fixed matrix. Split complex functions explicitly.
                for part in (("real", "imag") if graph.complex[k] else ("real",)):
                    z = factor if part == "real" else 1j*factor
                    entries[k, part].append((r+a, c+b, z))
                    if i != j:
                        entries[k, part].append((c+b, r+a, np.conj(z)))
                if len(entries) > 128:
                    raise Unsupported("more than 128 distinct parameter functions")
        base[r:stop, c:end] = const
        if i != j:
            base[c:end, r:stop] = const.T.conj()

    for i, (_, names) in enumerate(system.onsites):
        if names:
            block(i, i)
    for edge, (_, names) in enumerate(system.hoppings):
        if names:
            block(system.graph.tail(edge), system.graph.head(edge))

    def verify(matrix):
        if not np.isfinite(matrix.data).all():
            raise Unsupported("nonfinite coefficient matrix")
        if check:
            error = np.max(abs((matrix-matrix.getH()).data), initial=0.)
            if error > 1.e-13 * np.max(abs(matrix.data), initial=0.):
                raise Unsupported("cannot establish Hermiticity of coefficient matrices")

    base = base.tocsr()
    verify(base)
    slopes = []
    for values in entries.values():
        rows, cols, data = zip(*values)
        matrix = sparse.csr_matrix((data, (rows, cols)), shape=h.shape, dtype=complex)
        matrix.eliminate_zeros()
        verify(matrix)
        slopes.append(matrix)
    program = Program(graph, entries)
    predicted = base.copy()
    for value, slope in zip(program.evaluate([reference], np)[0], slopes):
        predicted += value*slope
    residual = np.max(abs((predicted-h).data), initial=0.)
    if not residual <= 1.e-12 * max(1., np.max(abs(h.data), initial=0.)):
        raise Unsupported("symbolic assembly disagrees with Kwant")
    return program, base, slopes


class LeadProgram:
    """Compile the cell and intercell submatrices of a periodic Builder.

    Only the rows in the fundamental cell are needed. Kwant includes the
    adjacent interface in the graph, with conjugate orientation on the
    reversed lead. Tracing the complete graph preserves those conventions.
    """
    def __init__(self, lead, reference):
        if type(lead) is not kwant.builder.InfiniteSystem or any(
                name in vars(lead) for name in ("cell_hamiltonian", "inter_cell_hopping",
                                                "hamiltonian", "hamiltonian_submatrix")):
            raise Unsupported("custom lead Hamiltonian")
        h, counts, _ = lead.hamiltonian_submatrix(
            params=reference, sparse=True, return_norb=True)
        offsets = np.r_[0, np.cumsum(counts)]
        self.width = w = int(offsets[lead.cell_size])
        if w > 160:
            raise Unsupported("lead cell too large for the dense coefficient basis")
        self.program, base, slopes = trace(lead, h.tocsr(), offsets, reference, True)
        # Only the cell rows are retained, including the interface columns.
        self.basis = np.stack([a[:w].toarray() for a in (base, *slopes)])
        self._gpu_basis = None
        self.btri_bs = self._detect_btri_bs()

    def sector(self, idx):
        """Square sub-lead on the orbitals `idx`, or None if it couples to the rest."""
        w = self.width
        if self.basis.shape[1:] != (w, 2 * w):
            return None
        idx = np.asarray(idx, dtype=np.intp)
        rest = np.setdiff1d(np.arange(w), idx)
        cell, hop = self.basis[:, :, :w], self.basis[:, :, w:]
        for part in (cell, hop):
            if (np.any(part[:, idx[:, None], rest[None, :]])
                    or np.any(part[:, rest[:, None], idx[None, :]])):
                return None
        block = copy.copy(self)
        block.width = len(idx)
        block.basis = np.concatenate([part[:, idx[:, None], idx[None, :]]
                                      for part in (cell, hop)], axis=2)
        block._gpu_basis = None
        block.btri_bs = block._detect_btri_bs()
        return block

    def _detect_btri_bs(self):
        w = self.width
        if w <= 4 or self.basis.shape[1:] != (w, 2 * w):
            return 0
        cells = self.basis[:, :, :w]
        hops = self.basis[:, :, w:]
        count = len(self.basis)
        for bs in (4, 3, 2, 1):
            if w % bs:
                continue
            nb = w // bs
            if 3 * nb * bs * bs * 16 > 48 * 1024:
                continue  # btri kernels need 3 * w * bs complex128 in shared memory
            diag_mask = np.eye(nb, dtype=bool)
            tri_mask = np.abs(np.arange(nb)[:, None] - np.arange(nb)[None, :]) <= 1
            hb = hops.reshape(count, nb, bs, nb, bs).transpose(0, 1, 3, 2, 4)
            if np.any(hb[:, ~diag_mask]):
                continue
            cb = cells.reshape(count, nb, bs, nb, bs).transpose(0, 1, 3, 2, 4)
            if np.any(cb[:, ~tri_mask]):
                continue
            return bs
        return 0

    def evaluate(self, points, xp=np):
        if self.program.preferred_host(points, xp):
            values = self.program.evaluate_host(points)
            weights_np = np.empty((len(points), 1 + values.shape[1]), dtype=np.complex128)
            weights_np[:, 0] = 1.0
            weights_np[:, 1:] = values
            weights = xp.asarray(weights_np)
        else:
            values = self.program.evaluate(points, xp)
            ones = xp.ones((len(points), 1), dtype=values.dtype)
            weights = xp.concatenate((ones, values), axis=1)
        if xp is np:
            basis = self.basis
        else:
            dev = getattr(getattr(xp, "cuda", None), "Device", None)
            key = (xp, dev().id if dev is not None else None)
            if self._gpu_basis is None or self._gpu_basis[0] != key:
                self._gpu_basis = (key, xp.asarray(self.basis))
            basis = self._gpu_basis[1]
        weights = weights.astype(basis.dtype, copy=False)
        rows = (weights @ basis.reshape(len(basis), -1)).reshape(
            len(points), *basis.shape[1:])
        return rows[:, :, :self.width], rows[:, :, self.width:]


class _Entries:
    """Evaluate identical operations at different sites as one array operation."""

    def __init__(self, graph, outputs):
        groups, slots, self.steps = {}, {}, []
        for i, (op, args) in enumerate(graph.nodes):
            if op == "input":
                name, item = args
                key = op, name
            elif op == "constant":
                key, item = (op, type(args)), args
            else:
                parents, item = zip(*(slots[j] for j in args))
                key = op, parents
            if key not in groups:
                groups[key] = len(self.steps)
                self.steps.append((key, []))
            group = groups[key]
            items = self.steps[group][1]
            slots[i] = group, len(items)
            items.append(item)
        self.steps = [(key, np.asarray(items).T) for key, items in self.steps]
        columns = defaultdict(list)
        for dst, node in enumerate(outputs):
            group, src = slots[node]
            columns[group].append((dst, src))
        self.writes = [(group, *np.asarray(pairs).T) for group, pairs in columns.items()]
        self.real = not any(graph.complex[i] for i in outputs)
        self.work = 16 * (len(graph.nodes) + 3 * len(outputs))

    def evaluate(self, inputs, out, xp):
        def take(a, ids):
            if a.shape[1] == 1:
                return a
            return a[:, xp.asarray(ids)]

        env = []
        for (op, source), ids in self.steps:
            if op == "input":
                col = inputs[source]
                value = col.reshape(len(col), -1)
            elif op == "constant":
                value = xp.asarray(ids)[None, :]
            else:
                args = [take(env[j], ix) for j, ix in zip(source, ids)]
                value = getattr(xp, op)(*args)
            env.append(value)
        for group, dst, src in self.writes:
            out[:, xp.asarray(dst)] = take(env[group], src)


def trace_entries(system, reference, columns, blocks):
    """Trace one scalar per orbital pair, including reverse hopping phases."""
    graph = _Graph()
    symbols = dict(reference)
    for name, value in columns.items():
        shape = value.shape[1:]
        entries = np.empty(shape, object)
        for i in range(entries.size):
            key = name, i
            entries.flat[i] = _Scalar(graph, graph.node(
                ("input", key), "input", key, value.dtype.kind == "c"))
        symbols[name] = entries.view(_Symbols) if shape else entries.item()
    outputs = []
    for i, j, nr, nc in blocks:
        value = system.hamiltonian(i, j, params=symbols)
        a = np.atleast_2d(np.asarray(value, dtype=object))
        if a.shape != (nr, nc):
            raise Unsupported("inconsistent symbolic block shape")
        outputs.extend(graph.index(v) for v in a.flat)
        if i != j:
            for v in a.T.flat:
                k = graph.index(v)
                outputs.append(graph.index(np.conjugate(v)) if graph.complex[k] else k)
    return _Entries(graph, outputs)
