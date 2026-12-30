"""Smaller open equations for mode-resolved waves and orbital densities."""
import kwant
import numpy as np
from scipy import sparse

from .compiled import _mode_contacts, _interfaces
from .observables import _constant_leads


def _static(lead):
    """Ordinary calls may have mutable callbacks. Only cache constant leads."""
    return (not lead.parameters and lead._cons_law is None and
            not any(x is not None for x in lead._symmetries) and
            # Other is Kwant's sentinel for a reversed hopping.
            not any(callable(x) and x is not kwant.builder.Other
                    for entries in (lead.onsites, lead.hoppings)
                    for x, _ in entries) and
            not any(name in vars(lead) for name in
                    ('cell_hamiltonian', 'inter_cell_hopping', 'hamiltonian',
                     'hamiltonian_submatrix', 'discrete_symmetry')))


def _parameters(system, params):
    return tuple((k, type(v), v) for k, v in (params or {}).items() if k in system.parameters)


def _spectral(lead, e, params, xp):
    """Return Σ and W with W W† = Γ for an exactly scalar intercell hopping."""
    from .surface import _uniform_lead
    h = lead.cell_hamiltonian(params=params)
    b = lead.inter_cell_hopping(params=params)
    if (b.shape != h.shape or not b.size or not b[0, 0] or
            not np.array_equal(b, np.eye(len(b))*b[0, 0]) or
            not np.array_equal(h, h.conj().T)):
        return None
    sigma, vectors, roots, edge = _uniform_lead([h], b[0, :1], [e], xp, channels=True)
    if bool(edge[0]):
        return None
    gamma = -2 * roots[0].imag
    select = gamma > 0
    w = vectors[0][:, select] * xp.sqrt(gamma[select])
    if xp is np:
        return sigma[0], w
    return sigma[0].get(), w.get()


def _assemble(system, e, params, norb, check, density, cache):
    """Use the same lead source as Kwant, or a spectral factor for LDOS."""
    import cupy as cp
    offsets = np.r_[0, np.cumsum(norb)]
    interfaces = _interfaces(system, offsets)
    n = offsets[-1]
    contact = np.concatenate(interfaces)
    if len(np.unique(contact)) != len(contact):
        return None
    device = None if cache is None else _parameters(system, params)
    if cache is not None and cache.get("device") == device:
        h = cache["hamiltonian"]
    else:
        h = system.hamiltonian_submatrix(params=params, sparse=True).tocsr()
        if cache is not None:
            cache.update(device=device, hamiltonian=h)
    if h.shape != (n, n):
        return None
    h = h - e * sparse.identity(n, format="csr")
    if check and len(h.data):
        tol = 1.e-13 * np.max(abs(h.data)) + 1.e-300
        if np.any(abs((h-h.getH()).data) > tol):
            raise ValueError("System Hamiltonian is not Hermitian. "
                             "Use option `check_hermiticity=False` if this is intentional.")
    blocks = []
    starts = np.r_[0, np.cumsum(list(map(len, interfaces)))]
    for i, (lead, ids) in enumerate(zip(system.leads, interfaces)):
        # Scan promises immutable callbacks. Only keys that affect this
        # particular lead are relevant when sweeping a gate in the device.
        key = static = None
        if cache is not None:
            key = (i, type(e), e, density, _parameters(lead, params))
        elif _static(lead):
            # Re-read the arrays too. Constant matrix-valued onsite and
            # hopping entries can still be mutated after finalization.
            static = (type(e), e, density, lead.cell_hamiltonian().tobytes(),
                      lead.inter_cell_hopping().tobytes())
        item = None if key is None else cache.get(key)
        if static is not None and lead in _constant_leads:
            prior, entry = _constant_leads[lead]
            if prior == static:
                item = entry
        if item is None:
            spectral = _spectral(lead, e, params, cp) if density else None
            if spectral is not None:
                sigma, w = spectral
                project = 1j * w.conj().T
                offset = np.eye(w.shape[1])
            else:
                # Eliminate only the outgoing-mode variables, keeping all
                # propagating and evanescent contributions to the self-energy.
                modes = lead.modes(e, params=params)
                if len(modes[1].sqrt_hop) != len(ids):
                    return None
                _, sigma, w, project, offset = _mode_contacts(
                    [modes], [np.arange(len(ids))], len(ids))
                # _contacts uses E-H and the opposite interior unknown.
                # Here H-E acts on the physical scattering wave.
                sigma, project = -sigma, -project
            item = sigma, w, project, offset
            if key is not None:
                size = sum(a.nbytes for a in item)
                if cache.get("bytes", 0) + size > 512 * 2**20:
                    cache.clear()
                cache["bytes"] = cache.get("bytes", 0) + size
                cache[key] = item
            elif static is not None:
                _constant_leads[lead] = static, item
        if item[0].shape != (len(ids), len(ids)):
            return None
        blocks.append(item)
    counts = [item[1].shape[1] for item in blocks]
    m = sum(counts)
    b = np.zeros((len(contact), m), complex)
    project = np.zeros((m, len(contact)), complex)
    offset = np.zeros((m, m), complex)
    sr, sc, sv = [], [], []
    start = 0
    for i, (sigma, rhs, proj, add) in enumerate(blocks):
        sel = slice(starts[i], starts[i + 1])
        modes = slice(start, start + counts[i])
        start += counts[i]
        b[sel, modes] = rhs
        project[modes, sel] = proj
        offset[modes, modes] = add
        ix, iy = np.nonzero(sigma)
        sr.append(interfaces[i][ix])
        sc.append(interfaces[i][iy])
        sv.append(sigma[ix, iy])
    coords = np.concatenate(sr), np.concatenate(sc)
    lhs = h + sparse.csr_matrix((np.concatenate(sv), coords), shape=h.shape)
    ix, iy = np.nonzero(b)
    rhs = sparse.csc_matrix((b[ix, iy], (contact[ix], iy)), shape=(n, m))
    return lhs, rhs, counts, (contact, project, offset) if check else None


def compact(system, e, params, check, incoming, norb, density, cache):
    if (not len(incoming) or len(incoming) != len(system.leads) or
            not np.isscalar(e) or not np.isrealobj(e) or
            type(system) is not kwant.builder.FiniteSystem or
            any(type(l) is not kwant.builder.InfiniteSystem or 'modes' in vars(l)
                for l in system.leads)):
        return None
    try:
        return _assemble(system, e, params, norb, check, density, cache)
    except np.linalg.LinAlgError:
        # The outgoing lead block can be singular even when the augmented
        # open system is nonsingular.
        return None
