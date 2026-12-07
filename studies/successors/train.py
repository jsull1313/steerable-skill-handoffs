"""Train independently initialized, goal-only SAC successors on native mirrored dynamics."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from plunger_bc.environment import UNIT
from plunger_bc.mirrored import MirroredPlungerEnv, MirroredScene
from plunger_bc.successors import delivery_action, delivery_frame


class FeasibleHandoff(MirroredPlungerEnv):
    """Sample supported red landings between the target and the opposite small cube."""

    def __init__(self, task, practice=False):
        super().__init__(render_mode=None)
        self.request = task
        self.practice = practice

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        rng = self.np_random
        sign = rng.choice([-1, 1])
        blue = sign * rng.uniform(0.32, 0.95)
        scene = MirroredScene(blue, rng.uniform(-0.93, 0.93))
        super().reset(options={"scene": scene})
        cube_sign = sign if self.request == "B" else -sign
        red_w, small_w = self.sizes["red"][0], self.sizes["blue"][0]
        near = (self.target_width + red_w) / 2
        far = abs(blue) * UNIT - (small_w + red_w) / 2
        red_center = UNIT - cube_sign * rng.uniform(near, far)
        self.state.red_x = red_center - red_w / 2
        self._episode_done = self.success()
        obs, info = self.begin_handoff(self.request)
        if not self.practice:
            return obs, info
        # Supply successful predecessor states for sparse-reward practice. The policy
        # still learns every action; all evaluation starts precede pickup.
        draw = rng.random()
        if draw < 0.5:
            return obs, info
        cube = self.active_box
        left, _, width, height = self.box(cube)
        center = left + width / 2
        if draw >= 0.75:
            progress = rng.uniform() if draw < 0.90 else rng.uniform(0.92, 1.0)
            center += progress * (UNIT - center)
            setattr(self.state, cube + "_x", center - width / 2)
            self.state.holding = cube
            self.state.contact_y = self.table_y + height
        self.state.plunger_x = center + rng.uniform(-0.9, 0.9) * (width / 2 - self.cup_radius)
        return self.features(), self.info()


class TrainingFrame(gym.Wrapper):
    def __init__(self, env, reflect):
        super().__init__(env)
        self.reflect = reflect
        self.observation_space = gym.spaces.Box(-8, 8, (13,), np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        features, self.direction = delivery_frame(obs, self.env.request, self.reflect)
        return features, info

    def step(self, action):
        action = action.copy()
        action[0] *= self.direction
        obs, reward, terminated, truncated, info = self.env.step(action)
        features, self.direction = delivery_frame(obs, self.env.request, self.reflect)
        return features, reward, terminated, truncated, info


def development(model, task, n=160):
    envs = [FeasibleHandoff(task) for _ in range(n)]
    observations = [env.reset(seed=17310000 + i)[0] for i, env in enumerate(envs)]
    active = list(range(n))
    successes = 0
    while active:
        actions = delivery_action(model, np.stack([observations[i] for i in active]))
        remaining = []
        for i, act in zip(active, actions, strict=True):
            observations[i], reward, done, trunc, _ = envs[i].step(act)
            if done or trunc:
                successes += int(reward)
            else:
                remaining.append(i)
        active = remaining
    steps = float(np.mean([env.steps for env in envs]))
    for env in envs:
        env.close()
    return successes, n, steps


class SelectCheckpoint(BaseCallback):
    def __init__(self, task, output):
        super().__init__()
        self.task, self.output = task, output
        self.best = (-1, -float("inf"))
        self.perfect = 0
        self.next_eval = 25000
        self.episodes = self.solved = 0

    def _on_step(self):
        self.episodes += int(self.locals["dones"].sum())
        self.solved += int(self.locals["rewards"].sum())
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += 25000
        wins, n, duration = development(self.model, self.task)
        row = dict(
            task=self.task,
            interactions=self.num_timesteps,
            episodes=self.episodes,
            training_successes=self.solved,
            wins=wins,
            n=n,
            mean_steps=duration,
        )
        print(json.dumps(row), flush=True)
        with (self.output / "development.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        if (wins, -duration) > self.best:
            self.best = wins, -duration
            self.model.save(self.output / f"skill-{self.task}.zip")
        self.perfect = self.perfect + 1 if wins == n else 0
        return self.perfect < 3


def train(task, seed, output, reflect, practice):
    output.mkdir(parents=True, exist_ok=True)
    if (output / f"skill-{task}.zip").exists():
        raise FileExistsError("Use a new run directory")
    env = DummyVecEnv(
        [lambda: TrainingFrame(FeasibleHandoff(task, practice=practice), reflect) for _ in range(8)]
    )
    try:
        model = SAC(
            "MlpPolicy",
            env,
            device="cpu",
            seed=seed,
            ent_coef=0.0,
            gamma=0.99,
            learning_rate=0.0003,
            buffer_size=200000,
            learning_starts=32000,
            batch_size=256,
            train_freq=8,
            gradient_steps=16,
            policy_kwargs=dict(net_arch=[128, 128]),
        )
        model.reflect_delivery = reflect
        model.delivery_task = task
        model.learn(400000, callback=SelectCheckpoint(task, output))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", choices=["B", "C", "both"], default="both")
    parser.add_argument("--unreflected", action="store_true")
    parser.add_argument("--practice-starts", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for task, seed in [("B", 197), ("C", 593)]:
        if args.task in ("both", task):
            train(task, seed, args.output, not args.unreflected, args.practice_starts)
