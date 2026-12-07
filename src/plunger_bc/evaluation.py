"""Independent, repeatable rollout seeds."""

import numpy as np


def episode_seed(base, scene_id, repeat):
    words = np.random.SeedSequence([base, scene_id, 0, repeat]).generate_state(2)
    return (int(words[0]) << 32 | int(words[1])) % (2**63 - 1)
