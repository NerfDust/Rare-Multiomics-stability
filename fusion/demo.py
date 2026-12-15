"""Train one fusion model on the toy task and show what it learned.

    python -m fusion.demo                     # adaptive fusion (attention + gates)
    python -m fusion.demo --fusion concat     # a baseline, for comparison

This only checks that the implementation learns. It is not an evaluation: one
seed, a fixed number of steps, no early stopping, no test set. The proper
training and validation procedure comes next.
"""

import argparse

import torch
import torch.nn.functional as F

from .modules import FUSION_KINDS, FusionClassifier, build_fusion
from .toy import ToyData, make_corrupted_views


def train_toy_model(
    kind: str = "adaptive",
    dim: int = 32,
    steps: int = 400,
    lr: float = 3e-3,
    batch_size: int = 128,
    n_train: int = 2000,
    n_val: int = 1000,
    n_classes: int = 10,
    seed: int = 0,
) -> tuple[FusionClassifier, ToyData, ToyData]:
    torch.manual_seed(seed)  # initial weights
    data = make_corrupted_views(n_train + n_val, n_classes=n_classes, seed=seed)
    train = data.subset(torch.arange(n_train))
    val = data.subset(torch.arange(n_train, n_train + n_val))
    in_dims = [x.shape[1] for x in data.xs]
    model = FusionClassifier(build_fusion(kind, in_dims, dim), n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    batches = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(steps):
        idx = torch.randint(n_train, (batch_size,), generator=batches)
        logits, _ = model([x[idx] for x in train.xs])
        loss = F.cross_entropy(logits, train.y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, train, val


@torch.no_grad()
def summarise(model: FusionClassifier, data: ToyData) -> dict[str, float]:
    """Accuracy, and the mean attention weight on corrupted and on clean sources
    of the corrupted samples (1/M each if the weights ignored corruption)."""
    model.eval()
    logits, out = model(data.xs)
    result = {
        "loss": F.cross_entropy(logits, data.y).item(),
        "accuracy": (logits.argmax(1) == data.y).float().mean().item(),
    }
    if out.weights is not None:
        clean_in_hit_rows = ~data.corrupted & data.corrupted.any(dim=1, keepdim=True)
        result["weight_on_corrupted"] = out.weights[data.corrupted].mean().item()
        result["weight_on_clean"] = out.weights[clean_in_hit_rows].mean().item()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fusion", default="adaptive", choices=FUSION_KINDS)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model, train, val = train_toy_model(args.fusion, steps=args.steps, seed=args.seed)
    n_params = sum(p.numel() for p in model.fusion.parameters())
    print(f"fusion={args.fusion}  fusion parameters={n_params}  steps={args.steps}  seed={args.seed}")
    for name, data in (("train", train), ("val", val)):
        stats = "  ".join(f"{k}={v:.3f}" for k, v in summarise(model, data).items())
        print(f"  {name:5s} {stats}")


if __name__ == "__main__":
    main()
