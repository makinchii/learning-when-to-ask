"""Check logged data: replay saved episodes from their seeds and actions, and compare.

Also runs a control: replays with one action changed, which must NOT match, so a
pass means the check can actually catch a difference.

Usage: python scripts/check_data.py [data_dir] [episodes]
"""

import sys

import numpy as np

sys.path.insert(0, ".")
from lwta.data import load  # noqa: E402
from lwta.env import BlindTurnEnv  # noqa: E402


def replay_matches(env, ep, actions) -> bool:
    obs, _ = env.reset(seed=int(ep["seed"]))
    for t, a in enumerate(actions):
        if not (np.array_equal(obs["grid"].astype(np.float16), ep["grid"][t])
                and np.array_equal(obs["vec"], ep["vec"][t])):
            return False
        obs, r, term, trunc, _ = env.step(a)
        if np.float32(r) != ep["reward"][t]:
            return False
    return np.array_equal(obs["vec"], ep["vec"][-1]) and (term or trunc)


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "runs/data"
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    eps = load(data_dir)
    env = BlindTurnEnv()
    picks = np.random.default_rng(0).choice(len(eps), size=min(k, len(eps)), replace=False)
    ok = sum(replay_matches(env, eps[i], eps[i]["action"][:-1]) for i in picks)
    print(f"replay: {ok}/{len(picks)} episodes match")

    caught = 0
    for i in picks:
        acts = eps[i]["action"][:-1].copy()
        t = len(acts) // 2
        acts[t, 0] = (acts[t, 0] + 1) % 3        # change one drive action mid-episode
        acts[t:, 0] = acts[t, 0]                 # and hold it, so the change has an effect
        caught += not replay_matches(env, eps[i], acts)
    print(f"control (one action changed): {caught}/{len(picks)} detected as different")


if __name__ == "__main__":
    main()
