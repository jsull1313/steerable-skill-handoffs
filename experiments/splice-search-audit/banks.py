"""Fixed demonstration banks and environment replays for the one-switch audit."""

from collections import deque
from pathlib import Path

import numpy as np
from gymnasium.envs.toy_text.frozen_lake import FrozenLakeEnv

from plunger_bc.batched import MirroredBatch
from plunger_bc.expert import expert_episode
from plunger_bc.mirrored import MirroredPlungerEnv, MirroredScene

ROOT = Path(__file__).resolve().parents[2]
SIZE = 16
WIDTH = 7
GOALS = (1, 5)


def shortest_demo(env, start, goal, rng):
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        state, prefix = queue.popleft()
        for action in rng.permutation(4):
            _, dest, _, terminal = env.P[state][int(action)][0]
            if dest == goal:
                return prefix + [action]
            if dest not in seen and not terminal:
                seen.add(dest)
                queue.append((dest, prefix + [action]))
    return None


def lake_trace(label, rng):
    while True:
        grid = np.full((WIDTH, WIDTH), b'F', dtype='S1')
        grid.ravel()[list(GOALS)] = b'G'
        start = int(rng.integers(3 * WIDTH, WIDTH**2))
        grid.ravel()[start] = b'S'
        holes = np.sort(rng.choice(np.flatnonzero(grid.ravel() == b'F'), 6, replace=False))
        grid.ravel()[holes] = b'H'
        env = FrozenLakeEnv(desc=grid, is_slippery=False)
        paths = [shortest_demo(env, start, g, rng) for g in GOALS]
        if all(paths):
            break
        env.close()
    states, _ = env.reset(seed=1)
    obs = []
    moves = paths[label]
    for t, action in enumerate(moves):
        obs.append([*divmod(states, WIDTH), t, *np.column_stack(np.divmod(holes, WIDTH)).ravel()])
        states, _, done, _, _ = env.step(action)
    assert done and states == GOALS[label]
    transitions = np.array([[env.P[s][a][0][1] for a in range(4)] for s in range(WIDTH**2)])
    env.close()
    return np.asarray(obs, np.float32), np.eye(4, dtype=np.float32)[moves], grid, transitions, start


def make_bank(task, seed, split, bank_id):
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.repeat([0, 1], SIZE // 2))
    obs, actions, grids, transitions, starts = [], [], [], [], []
    if task == 'claw':
        archive = ROOT / 'experiments/handoff-steering/expert-eight/banks' / f'{split}.npz'
        with np.load(archive) as saved:
            starts_in_file = saved['starts']
            # The archived test panel contains two copies of each layout.
            _, first = np.unique(starts_in_file, axis=0, return_index=True)
            unique_layouts = starts_in_file[np.sort(first)]
            coords = unique_layouts[bank_id * SIZE:(bank_id + 1) * SIZE]
            assert len(np.unique(coords, axis=0)) == SIZE
        with MirroredPlungerEnv() as env:
            for xy, label in zip(coords, labels, strict=True):
                o, a, _, _ = expert_episode(env, MirroredScene(*xy), 2 * int(label) - 1, rng)
                obs.append(o)
                actions.append(a)
    else:
        coords = []
        for label in labels:
            o, a, grid, transition, start = lake_trace(label, rng)
            obs.append(o)
            actions.append(a)
            grids.append(grid)
            transitions.append(transition)
            starts.append(start)
    return dict(obs=np.concatenate(obs), actions=np.concatenate(actions), labels=labels,
                ends=np.r_[0, np.cumsum([len(a) for a in actions])], xy=np.asarray(coords),
                grids=np.array(grids), transitions=np.array(transitions), starts=np.array(starts))


def execute(task, data, r, cuts, donors, donor_cuts):
    """Reset every attempt. Stop at terminal or end of the combined action tape."""
    ends = data['ends']
    lengths = cuts + np.diff(ends)[donors] - donor_cuts
    last = len(data['actions']) - 1
    if task == 'claw':
        lengths = np.minimum(lengths, MirroredPlungerEnv.max_steps)
        env = MirroredBatch(np.repeat(data['xy'][r:r + 1], len(cuts), axis=0))
    else:
        states = np.full(len(cuts), data['starts'][r])
        grid = data['grids'][r].ravel()
        # 0..3 indexes the Gymnasium discrete actions.
        commands = data['actions'].argmax(axis=1)
        cost = np.zeros(len(cuts), dtype=int)
        outcome = np.full(len(cuts), -1, dtype=int)
        done = np.zeros(len(cuts), dtype=bool)
    for t in range(lengths.max()):
        row = np.where(t < cuts, ends[r] + t, ends[donors] + donor_cuts + t - cuts)
        if task == 'claw':
            act = data['actions'][row.clip(0, last)].copy()
            act[t >= lengths] = 0
            env.step(act)
        else:
            live = (t < lengths) & ~done
            states[live] = data['transitions'][r, states[live], commands[row[live]]]
            cost += live
            done |= (grid[states] == b'G') | (grid[states] == b'H')
            for i, goal in enumerate(GOALS):
                outcome[live & (states == goal)] = i
    if task == 'claw':
        success = env.done & (env.steps <= lengths) & (env.steps > cuts)
        return np.where(success, env.outcome, -1), np.minimum(lengths, env.steps)
    return outcome, cost


def native_check(task, data, r, cut, donor, donor_cut):
    ends = data['ends']
    tape = np.concatenate([data['actions'][ends[r]:ends[r] + cut],
                           data['actions'][ends[donor] + donor_cut:ends[donor + 1]]])
    if task == 'claw':
        env = MirroredPlungerEnv()
        env.reset(options={'scene': MirroredScene(*data['xy'][r])})
    else:
        env = FrozenLakeEnv(desc=data['grids'][r], is_slippery=False)
        env.reset(seed=1)
    result = -1
    for steps, action in enumerate(tape, 1):
        command = action if task == 'claw' else int(action.argmax())
        state, _, done, trunc, info = env.step(command)
        if done or trunc:
            if task == 'claw' and info['success']:
                result = int(env.red_clear_side() == 'right')
            elif task == 'lake' and state in GOALS:
                result = GOALS.index(state)
            break
    env.close()
    return result, steps
