"""The paper's figure: road A11b from above, one moment of a real episode (never asking, tuning seeds, used).

  LWTA_ROAD=A11b LWTA_WM=runs/wm_a11b/wm_*.pt LWTA_LINE=0.08 python scripts/fig_turn.py [out.png]

The road is drawn turned a quarter: our car comes from the left, the hidden lane runs along the top. The shaded
area is the truck's shadow: the part of the road our car's eye cannot see at that moment (same sight lines as the
environment's). The label's distances are where a whole car in the oncoming lane would be out of sight. The frame is the first one, over the seeds tried, with our car waiting at the line, one oncoming
car in the shaded stretch and one beyond it.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Polygon, Rectangle

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import risk_learner as rl  # noqa: E402
from lwta.env import to_stop_line  # noqa: E402
from lwta.geometry import visible  # noqa: E402
from lwta.planner import Planner, PlannerAgent, RiskLineDriver  # noqa: E402
from lwta.road import HALF_BOX, LANE_WIDTH  # noqa: E402
from lwta.turn import CONNECTED, TurnEnv  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "out/submit/fig_turn.png"
BLUE, ORANGE, INK, ROAD, PAPER = "#1650d8", "#d9611a", "#0f1720", "#c9ced6", "#ffffff"
W, B = LANE_WIDTH, HALF_BOX
FAR = 86.0                                            # metres of the oncoming road shown


def frame():
    scene = dict(rl.PLAN["scenes"][rl.SCENE])
    scene.pop("risk_driver")
    env = TurnEnv({**CONNECTED, **scene, "cost": 0.0})
    planner = Planner(RiskLineDriver.WM)
    for seed in range(7_921_000, 7_921_200):
        torch.manual_seed(seed)
        agent = PlannerAgent(planner, "policy", request_fn=lambda feat, env: 0, driver=RiskLineDriver())
        env.reset(seed=seed)
        agent.reset(env)
        done = False
        while not done:
            act = agent.act(env)
            cars = env.oncoming()
            d = [to_stop_line(c) for c in cars]
            if (-2.0 <= env.ego_progress() <= 1.0 and not agent.driver.committed and len(cars) == 2
                    and 34 <= d[0] <= 46 and 66 <= d[1] <= 78
                    and not env.can_see(env.ego, cars[0]) and env.can_see(env.ego, cars[1])):
                return env, seed
            _, _, term, trunc, _ = env.step(act)
            done = term or trunc
    sys.exit("no frame found")


def T(p):
    """World (x right, y down, north up the page) to the page: our car comes from the left, its left is up."""
    p = np.atleast_2d(np.asarray(p, float))
    return np.column_stack([-p[:, 1], -p[:, 0]])


def box(ax, v, color, **kw):
    u = np.array([np.cos(v.heading), np.sin(v.heading)])
    n = np.array([-u[1], u[0]])
    c = [v.position + a * u * v.LENGTH / 2 + b * n * v.WIDTH / 2 for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    ax.add_patch(Polygon(T(c), closed=True, facecolor=color, edgecolor=PAPER, linewidth=0.8, zorder=5, **kw))


env, seed = frame()
fig, ax = plt.subplots(figsize=(3.5, 0.98), dpi=400)
# roads: the one our car is on (left to right on the page) and the cross street
ax.add_patch(Rectangle((-26, -2 * W), 26 + B + FAR, 4 * W, color=ROAD, zorder=0))
ax.add_patch(Rectangle((-2 * W, -15), 4 * W, 30, color=ROAD, zorder=0))
for x0, x1 in ((-26, -B), (B, B + FAR)):
    ax.plot([x0, x1], [0, 0], color="#b98a1c", lw=0.9, zorder=1)
    for y in (-W, W):
        ax.plot([x0, x1], [y, y], color=PAPER, lw=0.6, ls=(0, (5, 5)), zorder=1)
ax.plot([-B, -B], [-2 * W, 0], color=PAPER, lw=1.4, zorder=1)                    # our stop line
ax.plot([B, B], [0, 2 * W], color=PAPER, lw=1.4, zorder=1)                       # theirs

# the stretch of the oncoming lane our car cannot see right now
ys = -np.arange(B, B + FAR, 0.5)                                                 # world y along the hidden lane
rects, eye = env._rects(exclude=(env.ego, *env.oncoming())), env._eye(env.ego)
car = np.array([(0, 0), (-0.8, -2.3), (0.8, -2.3), (0.8, 2.3), (-0.8, 2.3)])    # a car's centre and corners, as can_see uses
seen = np.array([visible(eye, car + (-1.5 * W, y), rects).any() for y in ys])    # would a car here be seen at all?
hid = -ys[~seen]
lo, hi = hid.min(), hid.max()
# the truck's shadow: every point of the road ahead that our car's eye cannot see, on a 5 cm grid
gx, gy = np.meshgrid(np.arange(-B, B + FAR, 0.05), np.arange(-2 * W, 2 * W, 0.05))  # page coordinates, ahead of our car
world = np.column_stack([-gy.ravel(), -gx.ravel()])
dark = ~visible(eye, world, rects).reshape(gx.shape)
shade = np.zeros((*dark.shape, 4))
shade[dark] = (*matplotlib.colors.to_rgb(INK), 0.30)
ax.imshow(shade, extent=(-B, B + FAR, -2 * W, 2 * W), origin="lower", zorder=2, interpolation="nearest")
ax.text((lo + hi) / 2, 2 * W + 1.6, "the truck's shadow: hidden from our car", ha="center", va="bottom",
        fontsize=5.5, color=INK)

box(ax, env.truck, INK)
for c in env.oncoming():
    box(ax, c, ORANGE)
box(ax, env.ego, BLUE)
ego, truck = T(env.ego.position)[0], T(env.truck.position)[0]
ax.plot([ego[0], truck[0]], [ego[1], truck[1]], color=BLUE, lw=0.9, ls=(0, (3, 2)), zorder=4)
ax.text(ego[0] - 1, ego[1] - 3.2, "our car", ha="center", va="top", fontsize=5.5, color=BLUE)
ax.text(truck[0], -2 * W - 1.6, "truck, waiting to turn", ha="center", va="top", fontsize=5.5, color=INK)
ax.annotate("", xy=(-3, 12), xytext=(ego[0] + 3, ego[1]), zorder=3,
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8, connectionstyle="arc3,rad=0.45", alpha=0.6))
near, far = (T(c.position)[0] for c in env.oncoming())
mid = (near[0] + far[0]) / 2
ax.text(mid, -2 * W - 1.6, "oncoming cars", ha="center", va="top", fontsize=5.5, color=ORANGE)
ax.annotate("", xy=(near[0], near[1] - 1.6), xytext=(mid - 4, -2 * W - 1.2), zorder=6,
            arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.5))
ax.annotate("", xy=(far[0], far[1] - 1.6), xytext=(mid + 4, -2 * W - 1.2), zorder=6,
            arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.5))

ax.set_xlim(-26, B + FAR)
ax.set_ylim(-17, 17.5)
ax.set_aspect("equal")
ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)
fig.savefig(OUT, dpi=400, facecolor=PAPER)
d = [to_stop_line(c) for c in env.oncoming()]
print(f"{OUT}: seed {seed}, t = {env.time:.1f} s, oncoming cars {d[0]:.0f} and {d[1]:.0f} m from their stop line, "
      f"hidden stretch {lo - B:.0f} to {hi - B:.0f} m, truck centre {T(env.truck.position)[0][0] - B:.0f} m")
