# Steerable Skills for Skill Chaining

**[Read the paper (PDF, 19 pages)](output/pdf/steerable-skills.pdf)** · [LaTeX source](manuscript/steerable-skills.tex)

A claw clears a red block to make room for a second skill. Where it parks the block determines which cube the next skill can deliver. Two policies can clear the block equally often and park it on each side equally often overall, yet offer very different choices when started repeatedly from the same layout. The paper measures that choice, tests whether a controller can use it during execution, and asks how to learn a policy that offers a missing route.

[Watch the same clearance lead to different handoffs](manuscript/figures/claw-rollouts.gif) · [Run the simulator and train policies](EXPERIMENTS.md)

## Follow a result

| Paper | What to open |
| --- | --- |
| §2, Figures 1–4 and Tables 1–2. How are clearance, route availability and coverage measured? | [Mirrored claw simulator](src/plunger_bc/mirrored.py), [analytical policy maps](manuscript/theory_figure.py), [score calculations](manuscript/steerability_score_table.py), [finite-rollout estimator](src/plunger_bc/rollout_evaluation.py). Appendix A gives the bounds. |
| §3, Figure 5 and Table 3. Does selecting four action chunks improve actual delivery? | [Five-actor results](outputs/atlas-five-steering-1152-1m-local/results.md), [paired delivery differences](outputs/atlas-five-steering-1152-1m-local/paired-differences.csv), [five-seed learning curves](outputs/atlas-five-steering-1152-1m-local/training-seeds/results.md), [frozen actors and native rollout panels](outputs/atlas-native-bc-20261207a). |
| §3, Table 4. How much do more labels and scorer updates help? | [Fair-actor bank comparison](outputs/atlas-five-steering-1152-1m-local/actor-01/direct-training-size/results.md) and [separate duration-selection panel](outputs/atlas-five-steering-1152-1m-local/actor-01/direct-duration/results.md). |
| §3, Figure 6. How does steering compare with a goal-conditioned actor on the same labels? | [Delivery counts for every budget from 1 to 256 and per-request trials](experiments/handoff-steering/successor-conditioning/dense-budgets), [comparison protocol](experiments/handoff-steering/successor-conditioning/report.md). The [three-hallway experiment](experiments/radial-experts/full-rollout-steering/README.md) tests requests whose successful endings overlap. |
| §4, Figure 7. Can 50 demonstrations teach a route the expert never takes? | [Original and augmented banks and 60 fitted actors](experiments/lowdata-bc/fifty-demo-banks-and-actors.tar.gz), [bank support and replay costs](experiments/lowdata-bc/bank-support.csv), [scores, held-out outcomes and maps](experiments/lowdata-bc/checkins/2026-12-08-noon), [larger-bank comparison](manuscript/data/upsampling/budget-results.csv). Appendix B describes the sampler. |
| §5.1, Figure 8 and Table 5. What changes when an existing actor is adapted? | [Before/after scores and hashes](manuscript/data/full-draft-adaptation.csv), [paired rollout panels and example actors](outputs/width-donor-curves-20261208), [training code](studies/width_donor). Each comparison follows the same source checkpoint. |
| §5.2. Does an adapted policy help a real successor? | [Matched warm-start pilot by seed](experiments/policy-adaptation/initialization-pilot/per-seed.csv), [paired contrasts](experiments/policy-adaptation/initialization-pilot/paired.csv), [evaluation records](outputs/initialization-pilot), [continued-training comparison](experiments/policy-adaptation/claw-round-three/results.md). |

## Rebuild the paper

From the repository root, run the following command with Tectonic installed. All figures and table inputs are included.

```sh
tectonic manuscript/steerable-skills.tex --outdir output/pdf
```

## Reproduce the figures and tables

Install the locked Python 3.12 environment once. The `successors` extra loads the frozen delivery policies and `atlas` provides SciPy for fitting the maps.

```sh
uv sync --locked --extra successors --extra atlas
uv run --locked --extra successors --extra atlas pytest -q
```

Run these modules from the repository root with that environment active. Each writes its figure or table under [manuscript](manuscript).

```sh
source .venv/bin/activate
python -m manuscript.claw_figures                # Figures 1 and 2
python -m manuscript.claw_handoff_surfaces       # Figure 3, analytical policy
python -m manuscript.theory_figure               # Figure 4
python -m manuscript.steerability_score_table    # Table 2
python -m manuscript.diffusion_steering_results  # Figure 5 and steering tables
python -m manuscript.full_draft_figures          # Figures 6–8 and Table 5
```

Table 1 evaluates the closed-form expression in §2.3. The Table 3 rows are typeset in the source and can be checked against the [per-method measurements](outputs/atlas-five-steering-1152-1m-local/delivery.csv) and [native availability calculation](studies/handoff_steering/atlas_five_report.py). The [evidence guide](EVIDENCE.md) explains the archive formats, denominators and how to rerun individual fits.
