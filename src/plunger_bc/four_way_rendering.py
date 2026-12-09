"""Render the radial junction and replay placements from one reset."""

import colorsys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .four_way import FourWayPlungerEnv, FourWayScene
from .four_way_expert import four_way_expert_episode
from .rendering import BOX_COLORS

COLORS = {**BOX_COLORS, "orange": "#e89448"}


SIZE = 460
SCALE = SIZE / 2 - 12


def disk_color(name, index):
    if name in COLORS:
        return COLORS[name]
    rgb = colorsys.hsv_to_rgb((index * 0.618) % 1, 0.55, 0.83)
    return "#" + "".join(f"{round(255 * v):02x}" for v in rgb)


def render_cross(env):
    size = SIZE
    image = Image.new("RGB", (size, size), "#eceeea")
    draw = ImageDraw.Draw(image)
    scale = SCALE

    def xy(x, y):
        return round(size / 2 + x * scale), round(size / 2 - y * scale)

    def bounds(x, y, half):
        return (*xy(x - half, y + half), *xy(x + half, y - half))

    g = env.geometry
    ink = "#29373c"
    draw.polygon([xy(*p) for p in g.wall], fill="#fffdf7", outline="#798682", width=2)
    draw.polygon([xy(*p) for p in g.hub], fill="#a6d9b7", outline="#417958", width=2)
    for i, (task, name) in enumerate(env.task_box.items()):
        x, y = env.boxes[name]
        color = disk_color(name, i)
        draw.ellipse(bounds(x, y, g.radius), fill=color, outline=ink, width=1)
        fontsize = min(16, int(2 * g.radius * scale / (len(task) + 0.5)))
        if task != "A" and fontsize >= 7:
            font = ImageFont.load_default(size=fontsize)
            draw.text(
                xy(x, y),
                task,
                fill="white" if name in ("blue", "purple") else ink,
                anchor="mm",
                font=font,
                stroke_width=0,
            )

    # A ring leaves the block visible under the claw. Four tabs mark its grip.
    cx, cy = xy(*env.claw)
    r = max(1, round(g.cup * scale))
    draw.ellipse((cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2), outline="white", width=4)
    draw.ellipse((cx - r - 1, cy - r - 1, cx + r + 1, cy + r + 1), outline=ink, width=2)
    tab = 2 if env.grab else 5
    for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        draw.line(
            (cx + dx * r, cy + dy * r, cx + dx * (r + tab), cy + dy * (r + tab)), fill=ink, width=2
        )
    return np.asarray(image)


def make_four_way_gif(path, hallways=4):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    recordings = []
    with FourWayPlungerEnv(hallways=hallways) as env:
        scene = FourWayScene(0.74, tuple(0.58 * env.geometry.axes[-1]))
        directions = env.directions[:6]
        for direction in directions:
            _, actions, _, _ = four_way_expert_episode(env, scene, direction)
            env.reset(options={"scene": scene})
            frames = [Image.fromarray(env.render())]
            for action in actions:
                env.step(action)
                frames.append(Image.fromarray(env.render()))
            recordings.append(frames)

    movie = []
    panel, heading = 260, 30
    font = ImageFont.load_default(size=17)
    for i in range(max(map(len, recordings))):
        image = Image.new(
            "RGB", (2 * panel, ((len(recordings) + 1) // 2) * (panel + heading)), "white"
        )
        draw = ImageDraw.Draw(image)
        for j, frames in enumerate(recordings):
            x, y = (j % 2) * panel, (j // 2) * (panel + heading)
            draw.text((x + 12, y + 5), f"Hallway {directions[j]}", fill="#29373c", font=font)
            frame = frames[min(i, len(frames) - 1)]
            image.paste(frame.resize((panel, panel), Image.Resampling.LANCZOS), (x, y + heading))
        movie.append(image)
    durations = [100] * len(movie)
    durations[0], durations[-1] = 600, 1800
    movie[0].save(path, save_all=True, append_images=movie[1:], duration=durations, loop=0)
