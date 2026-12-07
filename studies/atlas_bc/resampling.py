"""Exact uniform-anchor resampling for continuous two-direction demonstrations."""

import numpy as np
from matplotlib.tri import Triangulation


def clip(polygon, normal, midpoint):
    new = []
    x, y = polygon[-1]
    nx, ny = normal
    c = nx * midpoint[0] + ny * midpoint[1]
    old = nx * x + ny * y - c
    for a, b in polygon:
        value = nx * a + ny * b - c
        if (value <= 0) != (old <= 0):
            fraction = old / (old - value)
            new.append((x + fraction * (a - x), y + fraction * (b - y)))
        if value <= 0:
            new.append((a, b))
        x, y, old = a, b, value
    return new


def neighbor_lists(sites):
    n = len(sites)
    if n == 1:
        return [[]]
    # Collinear input has only adjacent one-dimensional bisectors.
    direction = sites[np.argmax(np.sum((sites - sites[0]) ** 2, axis=1))] - sites[0]
    cross = (sites[:, 0] - sites[0, 0]) * direction[1] - (sites[:, 1] - sites[0, 1]) * direction[0]
    if np.max(np.abs(cross)) <= 1e-14 * np.dot(direction, direction):
        order = np.argsort(sites @ direction)
        edges = np.column_stack((order[:-1], order[1:]))
    else:
        edges = Triangulation(sites[:, 0], sites[:, 1]).edges
    adjacency = [[] for _ in range(n)]
    for i, j in edges:
        adjacency[i].append(j)
        adjacency[j].append(i)
    return adjacency


def cells(sites):
    sites = np.asarray(sites, dtype=float)
    assert sites.ndim == 2 and sites.shape[1] == 2 and len(sites) > 0
    assert np.all((sites >= 0) & (sites <= 1)) and len(np.unique(sites, axis=0)) == len(sites)
    area = np.zeros(len(sites))
    transport = np.zeros_like(area)
    radius = np.zeros_like(area)
    for i, neighbors in enumerate(neighbor_lists(sites)):
        s = sites[i]
        polygon = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        for j in neighbors:
            other = sites[j]
            polygon = clip(polygon, other - s, (other + s) * 0.5)
            if not polygon:
                raise ArithmeticError("An observed site lost its entire cell")
        x, y = polygon[-1][0] - s[0], polygon[-1][1] - s[1]
        for a, b in polygon:
            a, b = a - s[0], b - s[1]
            tri = (x * b - y * a) / 2
            assert tri >= -1e-12
            area[i] += tri
            transport[i] += tri * (x * x + y * y + x * a + y * b + a * a + b * b) / 6
            radius[i] = max(radius[i], a * a + b * b)
            x, y = a, b
    np.testing.assert_allclose(area.sum(), 1, atol=2e-10, rtol=0)
    assert np.all(area > 0) and np.all(transport >= 0)
    return area, transport, np.sqrt(radius)


def balance(coords, right, *, condition_on_support=False):
    """Project a uniform anchor and fair side. Optionally condition on observed strata."""
    x, h = coords.T
    points = np.column_stack((0.5 + (x - np.sign(x) * 0.635) / 0.63, 0.5 + h / 1.86))
    weights = np.zeros(len(coords))
    records = []
    supported = len(np.unique(np.column_stack((x > 0, right)), axis=0))
    if supported == 0:
        raise ValueError("The demonstration bank is empty")
    for positive in (False, True):
        for side in (False, True):
            take = ((x > 0) == positive) & (right == side)
            if not take.any():
                if condition_on_support:
                    records.append(
                        dict(blue_positive=positive, right=side, demonstrations=0, target_mass=0.0)
                    )
                    continue
                raise ValueError(
                    "A cube band has no observed demonstration of a requested direction"
                )
            sites, site_id, repetitions = np.unique(
                points[take], axis=0, return_inverse=True, return_counts=True
            )
            if len(sites) == take.sum():
                area, cost, radius = cells(points[take])
                episode_shares = area
            else:
                area, cost, radius = cells(sites)
                episode_shares = area[site_id] / repetitions[site_id]
            weights[take] = episode_shares / supported
            records.append(
                dict(
                    blue_positive=positive,
                    right=side,
                    demonstrations=int(take.sum()),
                    target_mass=float(weights[take].sum()),
                    transport_rms=float(np.sqrt(cost.sum())),
                    maximum_transport_radius=float(radius.max()),
                    largest_cell_area=float(area.max()),
                    conditional_ess=float(1 / (episode_shares @ episode_shares)),
                )
            )
    np.testing.assert_allclose(weights.sum(), 1, atol=2e-10, rtol=0)
    return weights, records
