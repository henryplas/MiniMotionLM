# eval_marginal_lm_v0.py
#
# Evaluate a trained marginal Motion LM on the marginal_lm_v0.npz dataset.
#
# It reports:
#   - token-level accuracy (on motion-token positions only, via loss_mask)
#   - average negative log-likelihood (NLL)
#   - perplexity = exp(NLL)
#
# Usage (from your waymo project root):
#   python eval_marginal_lm_v0.py \
#       --data marginal_lm_v0.npz \
#       --ckpt checkpoints_joint_lm_v0/minimotionlm-epoch=29-train_loss_epoch=0.7871.ckpt
#
# Optional:
#   --max_batches N   # evaluate only first N batches for a quick sanity check

import os
import glob
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

# Reuse the exact dataset + model definitions from training
from train_joint_lm_v0 import JointLMDataset, MotionLMModule

try:
    # Optional: reuse your config defaults if available
    import config_v0 as cfg
    BASE_DIR = getattr(cfg, "BASE_DIR", os.getcwd())
    DEFAULT_BATCH_SIZE = getattr(cfg, "BATCH_SIZE", 8)
    DEFAULT_NUM_WORKERS = getattr(cfg, "NUM_WORKERS", 4)
except Exception:
    BASE_DIR = os.getcwd()
    DEFAULT_BATCH_SIZE = 8
    DEFAULT_NUM_WORKERS = 4


def find_latest_checkpoint(ckpt_dir: str) -> str:
    """Return path to the most recently modified .ckpt file in ckpt_dir."""
    cands = glob.glob(os.path.join(ckpt_dir, "*.ckpt"))
    if not cands:
        raise FileNotFoundError(f"No .ckpt files found in {ckpt_dir}")
    cands.sort(key=os.path.getmtime)
    return cands[-1]


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
):
    model.eval()
    model.to(device)

    total_tokens = 0
    total_correct = 0
    total_loss = 0.0

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        input_ids = batch["input_ids"].to(device)   # [B, S]
        loss_mask = batch["loss_mask"].to(device)   # [B, S]

        # Standard next-token prediction setup
        x = input_ids[:, :-1]           # [B, S-1]
        y = input_ids[:, 1:]            # [B, S-1]
        label_mask = loss_mask[:, 1:]   # [B, S-1]

        logits = model(x)               # [B, S-1, V]

        B, S1, V = logits.shape
        logits_f = logits.reshape(B * S1, V)      # [B*S1, V]
        y_f = y.reshape(B * S1)                   # [B*S1]
        m_f = label_mask.reshape(B * S1)          # [B*S1]

        if not m_f.any():
            continue

        # Select only motion-token positions
        logits_sel = logits_f[m_f]               # [N, V]
        y_sel = y_f[m_f]                         # [N]

        # Sum-reduction so we can aggregate over batches
        loss = F.cross_entropy(logits_sel, y_sel, reduction="sum")

        pred = torch.argmax(logits_sel, dim=-1)
        correct = (pred == y_sel).sum().item()
        n_tokens = int(m_f.sum().item())

        total_loss += float(loss.item())
        total_correct += correct
        total_tokens += n_tokens

    if total_tokens == 0:
        raise RuntimeError("No labeled tokens found (loss_mask was empty).")

    avg_nll = total_loss / total_tokens
    ppl = float(np.exp(avg_nll))
    acc = float(total_correct) / float(total_tokens)

    return {
        "tokens": total_tokens,
        "avg_nll": avg_nll,
        "perplexity": ppl,
        "accuracy": acc,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=str,
        default=os.path.join(BASE_DIR, "marginal_lm_v0.npz"),
        help="Path to marginal_lm_v0.npz (or any NPZ in the JointLMDataset format).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Evaluation batch size.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help="Number of DataLoader workers.",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Path to .ckpt file. If omitted, use latest in checkpoints_joint_lm_v0.",
    )
    parser.add_argument(
        "--max_batches",
        type=int,
        default=None,
        help="If set, evaluate only this many batches.",
    )

    args = parser.parse_args()

    # Resolve dataset path
    data_path = args.data
    if not os.path.isabs(data_path):
        data_path = os.path.join(os.getcwd(), data_path)

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    print(f"[eval] Using dataset: {data_path}")

    # Build dataset / loader
    ds = JointLMDataset(data_path, overfit_n=None)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,  # deterministic evaluation
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # Resolve checkpoint
    ckpt_path = args.ckpt
    if ckpt_path is None:
        ckpt_dir = os.path.join(os.getcwd(), "checkpoints_joint_lm_v0")
        ckpt_path = find_latest_checkpoint(ckpt_dir)

    if not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(os.getcwd(), ckpt_path)

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"[eval] Using checkpoint: {ckpt_path}")

    # Load model from Lightning checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = MotionLMModule.load_from_checkpoint(ckpt_path, map_location="cpu")
    model = module.model  # underlying MiniMotionLM

    # Run evaluation
    metrics = evaluate_model(model, loader, device, max_batches=args.max_batches)

    print("\n[eval] Results:")
    print(f"  Tokens evaluated : {metrics['tokens']}")
    print(f"  Avg NLL          : {metrics['avg_nll']:.4f}")
    print(f"  Perplexity       : {metrics['perplexity']:.4f}")
    print(f"  Token accuracy   : {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
