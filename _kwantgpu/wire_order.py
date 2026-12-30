"""Geometric nested dissection of a nearest-neighbor wire with end contacts."""
from functools import lru_cache

import numpy as np


def wire_order(length, width, levels=10, leaf=8, split=False):
    """Return a cuDSS elimination order and bottom-up binary separator sizes.

    Each cut removes one row or column, so there is no bond between the
    children. The two or four retained columns come last in physical order.
    Both arrays use level order from leaves to root, including empty nodes.
    """
    if length < 3 or width < 1 or not 1 <= levels <= 16 or leaf < 1:
        raise ValueError("Invalid rectangle, tree depth or leaf size")
    if split and (length < 6 or levels < 2):
        raise ValueError("Split order needs two interior regions and at least two levels")
    sizes = [[] for _ in range(levels)]

    @lru_cache(None)
    def small(nx, ny):
        sites = np.arange(nx, dtype=np.int32)[:, None]*width + np.arange(ny, dtype=np.int32)
        if nx * ny <= leaf:
            return sites.ravel()
        if nx >= ny:
            mid = nx // 2
            return np.concatenate((small(mid, ny), small(nx-mid-1, ny) + (mid+1)*width,
                                   sites[mid]))
        mid = ny // 2
        return np.concatenate((small(nx, mid), small(nx, ny-mid-1) + mid+1, sites[:, mid]))

    chunks = [[] for _ in range(levels)]

    def visit(x, y, nx, ny, depth):
        if depth == levels - 1:
            group = small(nx, ny) + (x*width + y)
        elif nx >= ny and nx > 0:
            mid = nx // 2
            visit(x, y, mid, ny, depth+1)
            visit(x+mid+1, y, nx-mid-1, ny, depth+1)
            group = (x+mid)*width + y + np.arange(ny, dtype=np.int32)
        elif ny > 0:
            mid = ny // 2
            visit(x, y, nx, mid, depth+1)
            visit(x, y+mid+1, nx, ny-mid-1, depth+1)
            group = (x+np.arange(nx, dtype=np.int32))*width + y+mid
        else:
            visit(x, y, 0, 0, depth+1)
            visit(x, y, 0, 0, depth+1)
            group = np.empty(0, np.int32)
        chunks[depth].append(group)
        sizes[depth].append(len(group))

    ends = np.arange(width, dtype=np.int32)
    if split:
        mid = length // 2
        visit(1, 0, mid - 2, width, 1)
        visit(mid + 1, 0, length - mid - 2, width, 1)
        contacts = [ends + col*width for col in (0, mid-1, mid, length-1)]
        sizes[0].append(4 * width)
    else:
        visit(1, 0, length - 2, width, 0)
        contacts = [ends, ends + (length-1)*width]
        sizes[0][0] += 2 * width
    groups = [g for row in reversed(chunks) for g in row]
    order = np.concatenate([*groups, *contacts])
    tree = np.array([n for row in reversed(sizes) for n in row], dtype=np.int32)
    return order, tree
