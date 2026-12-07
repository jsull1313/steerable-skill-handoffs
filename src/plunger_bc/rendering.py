"""Render the moving cup, boxes, and table directly from simulator geometry."""

import numpy as np
from PIL import Image, ImageDraw

BOX_COLORS = {"red": "#d54438", "purple": "#844fb1", "blue": "#397cc6", "yellow": "#f5c542"}


def render_scene(env):
    if env.state is None:
        raise RuntimeError("Reset the environment before rendering")
    scale = 3
    width, height = 800, 220
    image = Image.new("RGB", (width * scale, height * scale), "#f7f5ef")
    draw = ImageDraw.Draw(image)
    ink = "#343437"

    def point(x, y):
        return round(x / env.width * (image.width - 1)), round(
            (1 - y / env.ceiling) * (image.height - 1)
        )

    def box(x, y, w, h, color, outline=ink):
        draw.rectangle([point(x, y + h), point(x + w, y)], fill=color, outline=outline, width=scale)

    box(0, 0, env.width, env.table_y, "#b5b5b5")
    box(env.target[0], 0, env.target_width, env.table_y, env.target_color)
    for name in env.sizes:
        box(*env.box(name), BOX_COLORS[name])
    x, y = env.state.plunger_x, env.state.plunger_y
    r = env.cup_radius
    collar = r * 0.39
    cap = y + r * 1.27
    box(x - r * 0.16, cap, r * 0.32, env.ceiling - cap, "#dcad78")
    a = np.linspace(0, np.arccos(collar / r), 32)
    arc = [(r * np.cos(t), r * np.sin(t)) for t in a]
    silhouette = (
        [point(x + dx, y + dy) for dx, dy in arc]
        + [point(x + collar, cap), point(x - collar, cap)]
        + [point(x - dx, y + dy) for dx, dy in reversed(arc)]
    )
    draw.polygon(silhouette, fill="#dc7180", outline=ink, width=scale)
    draw.rectangle((0, 0, image.width - 1, image.height - 1), outline=ink, width=3 * scale)
    return np.asarray(image.resize((width, height), Image.Resampling.LANCZOS))
