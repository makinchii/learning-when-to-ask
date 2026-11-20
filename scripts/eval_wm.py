"""World-model gate: is it good enough to plan with? Runs on the 250 held-out episodes.

Each check compares the ensemble to a simple baseline it has to beat:
  1. next-step ego speed/progress error vs. "nothing changes"
  2. "crash within K steps" ranking (AUC) from imagined rollouts with the real actions vs. 0.5 (chance)
  3. hidden car's intent, when a car is coming but the ego can't see it, vs. always guessing the majority
  4. "is a car coming", when the ego can't see one, vs. always guessing the majority
  5. value head vs. actual driving return (correlation)

Usage: python scripts/eval_wm.py
"""

import glob
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from lwta.data import load  # noqa: E402
from lwta.world_model import HID, K, N_ACT, WorldModel, one_hot_actions, pad_batch  # noqa: E402


def auc(score, label):
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = label.astype(bool)
    return (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())


@torch.no_grad()
def main():
    torch.set_num_threads(8)
    models = []
    for path in sorted(glob.glob("runs/wm/wm_*.pt")):
        m = WorldModel()
        m.load_state_dict(torch.load(path))
        m.eval()
        models.append(m)
    val = load("runs/data")[-250:]
    acc = {k: [] for k in ("vec_err", "vec_base", "crash_score", "crash_label", "yield_p", "yield_y",
                           "exist_p", "exist_y", "v", "ret")}
    for i in range(0, len(val), 25):
        b = pad_batch(val[i:i + 25])
        act = one_hot_actions(b["action"])
        prev = torch.cat([torch.zeros_like(act[:, :1]), act[:, :-1]], 1)
        Lr = b["vec"].shape[1] - (K + 1)
        vt = b["valid_t"][:, :Lr].reshape(-1)
        crash_now = (b["event"] == 1).float()
        # label: crash on one of the next K transitions
        lab = torch.stack([crash_now[:, k:k + Lr] for k in range(K)]).amax(0).reshape(-1)
        per = {"vec": [], "crash": [], "bel": [], "v": []}
        for m in models:
            h = m.filter(b["grid"], b["vec"], prev)
            per["bel"].append(m.belief_probs(h))
            per["v"].append(m.value(h)[..., 0])
            z = h[:, :Lr].reshape(-1, HID)
            alive, pc = torch.ones(z.shape[0]), torch.zeros(z.shape[0])
            for k in range(K):
                z = m.imagine(z, act[:, k:k + Lr].reshape(-1, N_ACT))
                p = m.event(z).softmax(-1)
                if k == 0:
                    per["vec"].append(m.vec_next(z)[:, :2])
                pc = pc + alive * p[:, 1]
                alive = alive * p[:, 0]
            per["crash"].append(pc)
        nxt = b["vec"][:, 1:Lr + 1, :2].reshape(-1, 2)
        cur = b["vec"][:, :Lr, :2].reshape(-1, 2)
        acc["vec_err"].append((torch.stack(per["vec"]).mean(0) - nxt).abs()[vt].numpy())
        acc["vec_base"].append((cur - nxt).abs()[vt].numpy())
        acc["crash_score"].append(torch.stack(per["crash"]).mean(0)[vt].numpy())
        acc["crash_label"].append(lab[vt].numpy())
        bel = torch.stack(per["bel"]).mean(0)
        L = b["label"]
        hidden_car = b["valid_o"] & (L[..., 0] > 0.5) & (L[..., 4] < 0.5)
        unseen = b["valid_o"] & ~((L[..., 0] > 0.5) & (L[..., 4] > 0.5))
        acc["yield_p"].append(bel[..., 3][hidden_car].numpy())
        acc["yield_y"].append(L[..., 3][hidden_car].numpy())
        acc["exist_p"].append(bel[..., 0][unseen].numpy())
        acc["exist_y"].append(L[..., 0][unseen].numpy())
        acc["v"].append(torch.stack(per["v"]).mean(0)[b["valid_t"]].numpy())
        acc["ret"].append(b["ret"][b["valid_t"]].numpy())
    a = {k: np.concatenate(v) for k, v in acc.items()}

    err, base = a["vec_err"].mean(0) * [10, 40], a["vec_base"].mean(0) * [10, 40]
    print(f"{len(models)} models, 250 held-out episodes")
    print(f"1. next-step error  speed {err[0]:.2f} m/s (baseline {base[0]:.2f})  "
          f"progress {err[1]:.2f} m (baseline {base[1]:.2f})")
    print(f"2. crash within {K // 5} s  AUC {auc(a['crash_score'], a['crash_label']):.3f} (chance 0.5), "
          f"{a['crash_label'].mean():.1%} of steps positive")
    yy = a["yield_y"]
    maj = max(yy.mean(), 1 - yy.mean())
    print(f"3. hidden car yields  accuracy {((a['yield_p'] > 0.5) == (yy > 0.5)).mean():.1%} "
          f"(majority {maj:.1%}), AUC {auc(a['yield_p'], yy):.3f}, n={len(yy)}")
    ey = a["exist_y"]
    maj = max(ey.mean(), 1 - ey.mean())
    print(f"4. car coming (unseen)  accuracy {((a['exist_p'] > 0.5) == (ey > 0.5)).mean():.1%} "
          f"(majority {maj:.1%}), AUC {auc(a['exist_p'], ey):.3f}, n={len(ey)}")
    print(f"5. value vs return  corr {np.corrcoef(a['v'], a['ret'])[0, 1]:.3f}")


if __name__ == "__main__":
    main()
