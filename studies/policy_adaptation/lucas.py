"""Lucas's independent-reference rarity reward and clipped denoising policy gradient."""

from copy import deepcopy

import numpy as np
import torch

from plunger_bc.files import atomic
from plunger_bc.rollout_evaluation import rollout

REFERENCES, SCORED, EPOCHS = 7, 8, 4
GROUP = REFERENCES + SCORED


def advantages(labels, eta):
    """Separate independent references; center each scored return on its other scored peers."""
    reference, scored = labels[:, :REFERENCES], labels[:, REFERENCES:]
    rewards = np.zeros(scored.shape, dtype=np.float32)
    for side in (0, 1):
        counts = (reference == side).sum(1, keepdims=True)
        bonus = 0.5 * (REFERENCES + 3) / (counts + 1)
        rewards += (scored == side) * (eta + bonus)
    return rewards - (rewards.sum(1, keepdims=True) - rewards) / (SCORED - 1)


def update(actor, source, optimizer, tape, advantage, generator, *, history_weight=None):
    # Per-transition clipped PPO, as in the grid study. Store the pre-clamp Gaussian draw.
    episode, enc, x, step, nxt, old = [torch.cat(items) for items in zip(*tape, strict=True)]
    std = actor.std[step, None]
    with torch.no_grad():
        anchor = source.reverse_mean(enc, x, step)
        old_logp = -0.5 * ((nxt - old) / std).square().sum(1)
        mismatch = ((actor.reverse_mean(enc, x, step) - old) / std).abs().max()
        if mismatch.item() > 0.005:
            raise RuntimeError("The recorded denoising transitions do not match the current actor")
    for _ in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        for ix in torch.randperm(len(x), generator=generator).split(768):
            mean = actor.reverse_mean(enc[ix], x[ix], step[ix])
            logp = -0.5 * ((nxt[ix] - mean) / std[ix]).square().sum(1)
            ratio = (logp - old_logp[ix]).exp()
            adv = advantage[episode[ix]]
            gain = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
            drift = 0.5 * ((mean - anchor[ix]) / std[ix]).square().sum(1)
            terms = 0.015 * drift - gain
            if history_weight is not None:
                terms = terms * history_weight[episode[ix]]
            loss = terms.sum() / (len(advantage) * actor.denoise)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()


def train(dest, source, layouts, seed, noise_seed, floor):
    dest.mkdir(parents=True, exist_ok=True)
    source.requires_grad_(False)
    actor = deepcopy(source).requires_grad_(True)
    optimizer = torch.optim.Adam(actor.parameters(), lr=8e-5)
    generator = torch.Generator().manual_seed(seed + 7213)
    checkpoints = dest / "resume.pt"
    eta, start = 1.0, 0
    log = []
    if checkpoints.exists():
        state = torch.load(checkpoints, weights_only=True)
        actor.load_state_dict(state["actor"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["generator"])
        eta, start, log = state["eta"], state["rounds"], state["log"]
    for index in range(start, len(layouts)):
        coords = np.repeat(layouts[index], GROUP, axis=0)
        tape = []

        def observe(active, enc, x, step, nxt, mean, tape=tape):
            scored = active % GROUP >= REFERENCES
            if scored.any():
                # Compact scored episode IDs; references generate outcomes only.
                ids = active[scored] // GROUP * SCORED + active[scored] % GROUP - REFERENCES
                tape.append(
                    (torch.from_numpy(ids), *(t[scored] for t in (enc, x, step, nxt, mean)))
                )

        outcome, duration, _, _ = rollout(
            actor, coords, index * len(coords), noise_seed=noise_seed, on_denoise=observe
        )
        labels = outcome.reshape(-1, GROUP)
        adv = torch.from_numpy(advantages(labels, eta).ravel())
        update(actor, source, optimizer, tape, adv, generator)
        success = float(np.mean(outcome >= 0))
        log.append(
            dict(
                round=index + 1,
                eta=eta,
                steps=int(duration.sum()),
                left=int((outcome == 0).sum()),
                right=int((outcome == 1).sum()),
                failures=int((outcome < 0).sum()),
                nonzero_advantages=int(adv.count_nonzero()),
            )
        )
        eta = max(0.0, eta + 0.5 * (floor - success))
        if (index + 1) % 16 == 0 or index + 1 == len(layouts):
            state = dict(
                actor=actor.state_dict(),
                optimizer=optimizer.state_dict(),
                generator=generator.get_state(),
                eta=eta,
                rounds=index + 1,
                log=log,
            )
            atomic(checkpoints, lambda f, state=state: torch.save(state, f))
            print("Lucas round", index + 1, "/", len(layouts), flush=True)
    final = dict(actor_config=actor.cfg, actor=actor.state_dict())
    atomic(dest / "policy.pt", lambda f: torch.save(final, f))
    return log
