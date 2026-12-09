# Full-rollout handoff steering on the three-hallway claw

The frozen Skill A actor is the 480,000-update keep-nearest-open donor-diverse checkpoint from OSCAR array 10323029, task 8. It was the closest measured checkpoint to the joint target of no failures and equal hallway probabilities. The disk layout is fixed, as in the actor's training. The comparison uses fresh cursor starts.

Each training start supplies one native A roll to termination. From a successful A endpoint, independent copies of the simulator run three fixed scripted successors, one per delivery disk. Each successor aligns over its disk, picks it up and carries it toward the target until delivery or timeout. A failed clearance gives three negative chain labels. The value model receives A's initial descriptor, current observation, and proposed four-action chunk. Its three logits estimate actual delivery for blue, yellow, and purple. Training uses the earlier simple-claw chunk critic and episode-uniform fit.

In evaluation, the critic ranks four fresh A chunks at each replan using the requested delivery head. Only the winning chunk executes. The unsteered control executes candidate zero, with its proposal noise stream paired to the steered arm. Each arm executes the requested successor after A terminates. There is no online simulator lookahead during ranking. The four-candidate policy uses more diffusion draws per decision.

```sh
uv run python -m studies.handoff_steering.radial_full_rollouts \
  experiments/radial-experts/full-rollout-steering/actor-480000.pt \
  experiments/radial-experts/full-rollout-steering
```

The saved training bank contains proposed chunks and their episode-level delivery labels. The held-out NPZs contain per-start A clearance and delivery outcomes. The paired interval resamples cursor starts across all three requests and reflects evaluation uncertainty for this critic and actor.

[Delivery figure](delivery.png) · [Results and hashes](summary.json)

Across 1,024 fresh starts and three requests per start, unsteered delivery was 1,986/3,072 and steered delivery was 3,004/3,072. The paired gain was 33.14 percentage points with a 95% layout-resampling interval of 31.51 to 34.77 points.
