"""Four native reset frames with their signed horizontal coordinates."""

from PIL import Image, ImageDraw, ImageFont

from ..mirrored import MirroredPlungerEnv, MirroredScene


def plot(path):
    scenes = [
        MirroredScene(0.32, -0.63),
        MirroredScene(0.32, 0.63),
        MirroredScene(-0.32, 0.63),
        MirroredScene(-0.86, 0.63),
    ]
    margin, header = 20, 42
    with MirroredPlungerEnv() as env:
        frames = []
        for scene in scenes:
            env.reset(options={"scene": scene})
            frames.append(Image.fromarray(env.render()))
    w, h = frames[0].size
    sheet = Image.new("RGB", (2 * w + 3 * margin, 2 * (h + header) + 3 * margin), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=24)
    for i, (scene, frame) in enumerate(zip(scenes, frames, strict=True)):
        x = margin + (i % 2) * (w + margin)
        y = margin + (i // 2) * (h + header + margin)
        label = f"Blue {scene.blue:+.2f}     Yellow {scene.yellow:+.2f}     Plunger {scene.plunger:+.2f}"
        draw.text((x, y), label, fill="#273440", font=font)
        sheet.paste(frame, (x, y + header))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
