"""Pointer and keyboard controls for the radial handoff environment."""

import numpy as np

from .four_way import FourWayPlungerEnv
from .four_way_rendering import SCALE, SIZE


def play_four_way(seed=None, hallways=4):
    import tkinter as tk
    from tkinter import ttk

    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title(f"{hallways}-hallway claw")
    root.resizable(False, False)
    title = ttk.Label(root, anchor="center", font=("TkDefaultFont", 15, "bold"))
    title.pack(fill="x", padx=12, pady=(12, 6))
    board = ttk.Label(root)
    board.pack()
    status = ttk.Label(root, anchor="center")
    status.pack(fill="x", pady=(8, 3))
    ttk.Label(
        root,
        text="Hold mouse to steer · Arrows nudge · Hold Space to grab · Release to drop · R resets",
    ).pack(padx=12, pady=(0, 12))

    arrows = {"Up": (0, 1), "Right": (1, 0), "Down": (0, -1), "Left": (-1, 0)}
    pointer = None
    pressed = []
    pending = {}
    with FourWayPlungerEnv(hallways=hallways) as env:

        def draw(info):
            # Keep a reference for as long as Tk displays the frame.
            board.image = ImageTk.PhotoImage(Image.fromarray(env.render()))
            board.configure(image=board.image)
            if env.task == "A":
                title.configure(
                    text="Clear the green target"
                    if not info["success"]
                    else f"Red blocks hallway {info['clear_direction']}"
                )
            else:
                title.configure(text=f"Deliver the {env.task_box[env.task]} disk to the target")
            if info["horizon_reached"]:
                message = "Time is up. Press R to try another layout."
            elif info["success"]:
                message = (
                    "Click the delivery disk you want to bring to the center."
                    if env.task == "A"
                    else f"{env.task_box[env.task].capitalize()} delivered. Press R for a new layout."
                )
            elif info["event"] == "pickup_missed":
                message = "Move over the disk and press Space again."
            elif info.get("movement_event") == "transport_blocked":
                message = "Another disk blocks this hallway."
            elif info.get("movement_event") == "wall_blocked":
                message = "The hallway wall blocks this move."
            else:
                message = f"Holding {env.holding}" if env.holding else "Claw empty"
            status.configure(text=message)

        def step(move=(0, 0)):
            if not env.episode_done:
                *_, info = env.step((*move, int("space" in pressed)))
                draw(info)

        def key_down(event):
            key = event.keysym
            if key in pending:
                root.after_cancel(pending.pop(key))
            if key in pressed:
                return
            pressed.append(key)
            if key.lower() == "r":
                _, info = env.reset()
                draw(info)
            elif key.upper() in list(env.task_box)[1:] and env.task == "A" and env.success():
                _, info = env.begin_handoff(key.upper())
                draw(info)
            elif key == "space" or key in arrows:
                step(arrows.get(key, (0, 0)))

        def release(key):
            pending.pop(key, None)
            if key in pressed:
                pressed.remove(key)
                if key == "space":
                    step()

        def key_up(event):
            key = event.keysym
            if key in pressed and key not in pending:
                # Some Tk backends send synthetic release/press pairs during key repeat.
                pending[key] = root.after_idle(release, key)

        def unfocus(_event):
            nonlocal pointer
            pointer = None
            for callback in pending.values():
                root.after_cancel(callback)
            pending.clear()
            for key in pressed.copy():
                release(key)

        def point(event):
            return np.array([(event.x - SIZE / 2) / SCALE, (SIZE / 2 - event.y) / SCALE])

        def mouse_down(event):
            nonlocal pointer
            where = point(event)
            if env.task == "A" and env.success():
                for task, name in list(env.task_box.items())[1:]:
                    if np.linalg.norm(where - env.boxes[name]) <= max(
                        env.geometry.radius, 1 / SCALE
                    ):
                        _, info = env.begin_handoff(task)
                        draw(info)
                        break
            else:
                pointer = where

        def mouse_drag(event):
            nonlocal pointer
            if pointer is not None:
                pointer = point(event)

        def mouse_up(_event):
            nonlocal pointer
            pointer = None

        def tick():
            if pointer is not None:
                error = pointer - env.claw
                if np.linalg.norm(error) > 0.001:
                    step(error / max(env.step_size, np.linalg.norm(error)))
            elif any(k in arrows for k in pressed):
                step(np.clip(np.sum([arrows[k] for k in pressed if k in arrows], axis=0), -1, 1))
            root.after(65, tick)

        board.bind("<ButtonPress-1>", mouse_down)
        board.bind("<B1-Motion>", mouse_drag)
        board.bind("<ButtonRelease-1>", mouse_up)
        root.bind("<KeyPress>", key_down)
        root.bind("<KeyRelease>", key_up)
        root.bind("<FocusOut>", unfocus)
        _, info = env.reset(seed=seed)
        draw(info)
        root.after(85, tick)
        root.mainloop()
