# Continuous uniform-start expert demonstrations

Each ZIP is a standalone dataset. Its name gives the right-placement probability as a percentage and the exact number of complete expert episodes. The two conditions share the same continuous starts, in the same order. Within a condition, the smaller budgets are exact prefixes of the larger ones. Use start IDs to keep related examples together when splitting paired datasets.

Purple position is uniform across the two equal-length bands from −0.95 to −0.32 and from +0.32 to +0.95. Plunger position is independently uniform from −0.93 to +0.93. A Bernoulli draw selects the direction per demonstration. Both direction and controller variation use independent streams across the two conditions. The collection seed is 2026120607. There is one draw of the demonstration bank for each condition.

## Reading an episode

The ZIP contains a manifest and ordered NumPy shards. The following reads the first complete episode without extracting the dataset.

```python
from pathlib import Path
from zipfile import ZipFile
import io
import json
import numpy as np

path = Path(__file__).resolve().parent / "right90-4800.zip"  # in a script beside the ZIP
with ZipFile(path) as archive:
    manifest = json.loads(archive.read("manifest.json"))
    shard = manifest["shards"][0]
    with np.load(io.BytesIO(archive.read(shard["path"]))) as batch:
        i = 0
        begin, end = batch["offsets"][i:i+2]
        observations = batch["obs"][begin:end]       # observations before each action, (steps, 26)
        actions = batch["actions"][begin:end]         # (steps, 2)
        final_observation = batch["final_obs"][i]     # (26,)
        start_descriptor = batch["episode_start"][i]  # (23,)
        purple, plunger = batch["scene"][i]           # original float64 coordinates
        right = bool(batch["right"][i])               # achieved terminal side
        start_id = shard["first"] + i                # global zero-based index, shared across conditions
```

At every episode's last transition the expert achieved its requested side and the environment terminated successfully. The scalar Gym expert was checked against the batched collector on both directions in every shard, including every observed step, action, reset descriptor and terminal observation in that sample. The independent read-back checked terminal placement geometry and episode alignment across the complete banks. Dataset hashes, realized counts, transition totals and generator source hashes are in `verification.json`.
