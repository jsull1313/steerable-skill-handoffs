# Balanced three-hallway BC with 100 expert demonstrations

This experiment compares nine fits at 600,000 optimizer updates. Uniform, nearest, and keep-nearest-open each contribute the same 100 original trajectories used in the earlier radial BC experiment. Each fit starts from the same width-128 initialization and uses the existing radial four-action chunks, eight denoising steps, Adam learning rate of 0.0003, and batch size 256. The earlier 600k plain actor for each expert is the paired baseline. The pooled actor's 300-trajectory budget falls outside this comparison.

| Method | Episode sampling | Action-chunk sampling |
|---|---|---|
| Global upsampling | Draw one of the three hallway outcomes uniformly, then draw an original episode with that outcome uniformly. | Uniform time |
| Local upsampling | Draw a uniform cursor anchor and a uniform hallway, then choose the nearest original episode for that hallway. Exact Voronoi areas give the episode weights on the square. | Uniform time |
| Donor diverse | Rank observed joins by the existing donor-diverse proposal rule and replay them in the radial simulator. Add at most one verified alternate per recipient. Use adaptive start-descriptor weights calibrated by pilot denoising loss and 65,536 new unlabeled cursor anchors. | Cross-fitted learned decision anchors with the 25% focus mixture and importance correction |

The local method uses the full square with the fixed disk layout. In a region with no original examples of a given hallway, its nearest examples can come from another region. To keep shared ancestry out of the decision-focus holdout, donor proposals stay within one of four randomly assigned groups of original starts. Donor-diverse therefore uses extra simulator steps and additional unlabeled starts. The update budget, optimizer and unaveraged checkpoint convention match the radial plain comparison.

The [prepared bank manifest](banks/design.json) records original outcome counts, replay budget, eligible donors, accepted joins, and effective episode counts. The donor bank stores its proposal ledger in recipient, recipient cut, donor, donor cut, target, observed outcome, and replay-step order. Episode indices refer to the source expert's original 100. Every bank assigns exactly one-third total sampling mass to each hallway.

| Source expert | Original trajectories | Verified donor additions | Distinct accepted donors |
|---|---:|---:|---:|
| Uniform | 100 | 94 | 47 |
| Nearest | 100 | 99 | 48 |
| Keep-nearest-open | 100 | 100 | 46 |

## Run the comparison

From the paper checkout with the atlas dependencies installed, regenerate the prepared banks if needed.

```sh
uv run --extra atlas python -m studies.radial_balanced prepare \
  experiments/radial-experts/paired-100.npz \
  experiments/radial-experts/balanced-100-600k/banks
```

Run the nine fits. Each method and expert writes to a distinct checkpoint path. A single method and expert can also be run independently with the inner command.

```sh
root=experiments/radial-experts/balanced-100-600k
for method in global local donor-diverse; do
  for expert in uniform nearest keep-nearest-open; do
    uv run --extra atlas python -m studies.radial_bc \
      "$root/banks/$expert/$method.npz" "$root/fits/$method" "$expert" \
      --updates 600000 --checkpoints 120000 240000 360000 480000 || exit 1
  done
done
uv run --extra atlas python -m studies.radial_balanced report \
  "$root" experiments/radial-experts/plain-bc-100-600k
```

Each checkpoint is evaluated at the same 128 held-out starts and 16 noise seeds per start as the plain baseline. The report includes clearance, per-hallway counts, the number of starts where all three outcomes appeared, and the mean probability that four draws include a requested hallway, averaged over uniformly requested hallways. It also reports empirical total variation from `(1/3, 1/3, 1/3, 0)` across blue, yellow, purple, and failure at each start. This empirical distance includes sampling error from the 16 rollouts per start.
