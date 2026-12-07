"""Animate two genuine expert trajectories from a common start."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .environment import PlungerEnv, Scene
from .expert import expert_episode
from .mirrored import MirroredPlungerEnv, MirroredScene


def make_gif(path, *, mirrored=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scene = MirroredScene(0.59, -0.51) if mirrored else Scene(0.59, -0.51)
    with MirroredPlungerEnv() if mirrored else PlungerEnv() as env:
        recordings = []
        for side in (-1, 1):
            _, commands, _, _ = expert_episode(env, scene, side, np.random.default_rng(146))
            env.reset(options={"scene": scene})
            frames = [Image.fromarray(env.render())]
            for action in commands:
                env.step(action)
                frames.append(Image.fromarray(env.render()))
            recordings.append(frames)
    save_gif(path, recordings, ("Left placement", "Right placement"))


def save_gif(path, recordings, labels):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    movie = []
    for i in range(max(map(len, recordings))):
        image = Image.new("RGB", (800, 312), "white")
        draw = ImageDraw.Draw(image)
        for row, (frames, label) in enumerate(zip(recordings, labels, strict=True)):
            y = 153 * row
            draw.text((14, y + 3), label, font=ImageFont.load_default(size=19), fill="#242a33")
            frame = frames[min(i, len(frames) - 1)].resize((450, 124), Image.Resampling.LANCZOS)
            image.paste(frame, (175, y + 24))
        movie.append(image.crop((0, 0, 655, 305)))
    durations = [125] * len(movie)
    durations[0] = 550
    durations[-1] = 1250
    movie[0].save(
        path, save_all=True, append_images=movie[1:], duration=durations, loop=0, disposal=2
    )


def policy_gif(path, checkpoint):
    """Show the first successful left and right samples from the same policy and scene."""
    import torch

    from .policy import load_policy

    actor = load_policy(checkpoint)
    selected = {}
    with torch.no_grad(), PlungerEnv() as env:
        for seed in range(128):
            scene = Scene(0.59, -0.51)
            obs, _ = env.reset(options={"scene": scene})
            start = env.descriptor()
            generator = torch.Generator().manual_seed(seed)
            actions = []
            done = False
            while not done:
                chunk = actor.sample(actor.encode(obs, start), generator=generator)[0].numpy()
                for action in chunk:
                    obs, _, done, _, info = env.step(action)
                    actions.append(action)
                    if done:
                        break
            side = env.red_clear_side()
            if info["success"] and side not in selected:
                env.reset(options={"scene": scene})
                frames = [Image.fromarray(env.render())]
                for action in actions:
                    env.step(action)
                    frames.append(Image.fromarray(env.render()))
                selected[side] = (seed, frames)
            if len(selected) == 2:
                break
    if len(selected) != 2:
        raise ValueError("Both directions were not observed in 128 samples")
    seeds, recordings = zip(*(selected[k] for k in ("left", "right")), strict=True)
    save_gif(path, recordings, tuple(f"Policy seed {seed}" for seed in seeds))
    print("Illustrated policy seeds:", *seeds)
