"""Expert right-placement probabilities at each grid location."""

import numpy as np

from .environment import PLUNGER, PURPLE


def candidate_maps(purple=PURPLE, plunger=PLUNGER, tile=(3, 4)):
    """Return right-placement probabilities in tenths, indexed [plunger, purple]."""
    x, y = np.meshgrid(purple, plunger)
    row, col = np.indices(x.shape)
    # In each band, measure radius in units of its half-width and the plunger span.
    radius = np.hypot((np.abs(x) - 0.635) / 0.315, y / 0.93)
    ring_odds = 0.5 + np.sign(x) * 0.4 * np.cos(2 * np.pi * radius)
    gradient = np.clip(0.5 + 0.28 * (x / 0.95 + y / 0.93), 0.1, 0.9)
    shuffle = np.random.default_rng(4751).permutation((col % 2).ravel()).reshape(x.shape)
    patterns = [
        ("Purple-side split", "Place right whenever purple starts on the right.", x > 0),
        (
            "Same-side quadrants",
            "Place right whenever purple and plunger start on the same side.",
            x * y > 0,
        ),
        (
            "Wavy boundary",
            "Place right above a sinusoidal boundary and left below it.",
            y > 0.65 * np.sin(2 * np.pi * x / 0.80),
        ),
        (
            "Diagonal gradient",
            "Moving either center right raises the chance of a right placement.",
            gradient,
        ),
        (
            "Broad checkerboard",
            f"Each tile spans {tile[0]} purple positions and {tile[1]} plunger positions.",
            (col // tile[0] + row // tile[1]) % 2,
        ),
        (
            "Single-cell checkerboard",
            "Moving one row or one column flips the placement side.",
            (row + col) % 2,
        ),
        ("Alternating rows", "Only the plunger matters. Each new row flips the side.", row % 2),
        ("Alternating columns", "Only purple matters. Each new column flips the side.", col % 2),
        (
            "Soft rings",
            "Ring probabilities alternate and reverse between the two bands.",
            ring_odds,
        ),
        (
            "Balanced shuffle",
            f"{x.size // 2} scenes per side, assigned by a fixed random shuffle.",
            shuffle,
        ),
    ]
    result = []
    for title, description, probability in patterns:
        tenths = np.rint(10 * probability).astype(int)
        assert tenths.shape == x.shape and np.all((0 <= tenths) & (tenths <= 10))
        assert tenths.sum() == 5 * tenths.size, title
        result.append((title, description, tenths / 10))
    return result


def gradual_maps(purple=PURPLE, plunger=PLUNGER):
    """Use exact 50-demo proportions and mirror-symmetric deviations from 50/50."""
    x, y = np.meshgrid(purple / max(purple), plunger / max(plunger))

    def bump(x, y):
        return np.exp(-0.5 * (((x - 0.67) / 0.26) ** 2 + ((y - 0.37) / 0.41) ** 2))

    fields = [
        ("11. Plunger ramp", "Moving the plunger right gradually favors a right placement.", y),
        (
            "12. Soft quadrants",
            "Starting on the same side favors right, increasingly toward the walls.",
            x * y,
        ),
        (
            "13. Curved wave",
            "Rightward probability rises and falls in broad, curved bands.",
            np.sin(np.pi * (0.80 * y + 0.35 * np.sin(np.pi * x))),
        ),
        (
            "14. Two local preferences",
            "Two local biases fade to 50/50 with distance.",
            bump(x, y) - bump(-x, -y),
        ),
    ]
    maps = []
    for title, description, field in fields:
        nright = 25 + np.rint(15 * field).astype(int)
        assert nright.min() >= 10 and nright.max() <= 40
        assert nright.sum() == 25 * nright.size
        maps.append((title, description, nright / 50))
    return maps
