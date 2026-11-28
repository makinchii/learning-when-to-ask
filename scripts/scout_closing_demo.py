"""Scout only: one episode of the blocked lane as a GIF, never asking (top) against told every plan (bottom).

    python scripts/scout_closing_demo.py <seed>

Hand-written driver in both. Writes out/scout_closing_<seed>.gif. No window is opened.
"""

import os
import sys

import imageio
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lwta.scout_closing import ClosingLane, Driver  # noqa: E402

W_PX, PANEL, SCALE, YS = 960, 150, 5.0, 9.0
BEHIND = 120.0                       # metres of road shown behind the ego
BG, ROAD, LINE, TEXT = (246, 244, 240), (226, 223, 216), (160, 156, 148), (40, 40, 40)
CAR, LEAVING, EGO, BLOCK, TOLD = (95, 99, 104), (232, 140, 30), (38, 110, 220), (200, 50, 45), (232, 140, 30)


def panel(env: ClosingLane, driver: Driver, title: str, finished) -> Image.Image:
    img = Image.new("RGB", (W_PX, PANEL), BG)
    d = ImageDraw.Draw(img)
    x0 = env.xe - BEHIND
    px = lambda x: (x - x0) * SCALE
    py = lambda y: 78 + y * YS
    d.rectangle([0, py(-6), W_PX, py(6)], fill=ROAD)
    for y in (-6, 6):
        d.line([0, py(y), W_PX, py(y)], fill=LINE, width=2)
    for y in (-2, 2):
        for x in range(0, W_PX, 28):
            d.line([x, py(y), x + 14, py(y)], fill=LINE, width=1)

    def car(x, y, color, outline=None):
        d.rectangle([px(x - 2.5), py(y - 1), px(x + 2.5), py(y + 1)], fill=color, outline=outline, width=3)

    d.rectangle([px(env.block - 1.5), py(3), px(env.block + 1.5), py(5)], fill=BLOCK)
    d.text((px(env.block) - 22, py(6) + 4), "blocked", fill=BLOCK)
    for k in range(env.n):
        if env.y[k] < -3.4:
            continue
        told = driver.known is not None and driver.known[k] and env.leaves[k]
        car(env.x[k], env.y[k], LEAVING if env.signal[k] else CAR, TOLD if told and not env.signal[k] else None)
    car(env.xe, float(env.ego.position[1]), EGO)
    d.text((10, 8), title, fill=TEXT)
    d.text((10, 26), f"t = {env.t:4.1f} s" if finished is None else f"past the blockage after {finished:.1f} s", fill=TEXT)
    d.text((W_PX - 330, 8), "orange: blinker on, turning off   outlined: told it will", fill=TEXT)
    return img


def main():
    seed = int(sys.argv[1])
    runs = [(ClosingLane(seed), Driver("none", "back"), "Never asks"), (ClosingLane(seed), Driver("all", "back"), "Told every car's plan")]
    finished = [None, None]
    frames, k = [], 0
    while any(f is None for f in finished) or k % 2:
        for i, (env, driver, _) in enumerate(runs):
            if not env.done:
                env.step(*driver.act(env))
                if env.done:
                    finished[i] = env.t
        if k % 2 == 0:
            frame = Image.new("RGB", (W_PX, 2 * PANEL), BG)
            for i, (env, driver, title) in enumerate(runs):
                frame.paste(panel(env, driver, title, finished[i]), (0, i * PANEL))
            frames.append(np.asarray(frame))
        k += 1
    frames += [frames[-1]] * 15
    os.makedirs("out", exist_ok=True)
    path = f"out/scout_closing_{seed}.gif"
    imageio.mimsave(path, frames, duration=0.1, loop=0)
    print(path, "never asks %.1f s, told %.1f s" % tuple(finished))


if __name__ == "__main__":
    main()
