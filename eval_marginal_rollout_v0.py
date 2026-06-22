# eval_marginal_rollout_v0.py
#
# Autoregressive rollout evaluation for the marginal Motion LM.
#
# What it does:
#   - Loads marginal_lm_v0.npz (single-agent LM dataset format).
#   - Loads a marginal checkpoint (e.g., epoch=29, train_loss=0.7871).
#   - For a subset of sequences:
#       * Uses the first K motion tokens as a prefix (teacher-forced).
#       * Autoregressively generates future motion tokens with the model.
#       * Decodes both GT and predicted tokens to 2D positions via the codebook.
#       * Computes ADE and FDE over the rollout horizon.
#
# Usage (from your waymo project root):
#   python eval_marginal_rollout_v0.py \
#       --data marginal_lm_v0.npz \
#       --ckpt checkpoints_joint_lm_v0/minimotionlm-epoch=29-train_loss_epoch=0.7871.ckpt \
#       --num_examples 100 \
#       --prefix_motion_len 10 \
#       --horizon 30
#
# All distances are in the same units as the original dx, dy (meters in Waymo).

import os
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from train_joint_lm_v0 import JointLMDataset, MotionLMModule
from motion_tokens import load_codebook
from motion_preproc import BASE_DIR

# ---------------------------------------------------------------------
# Helpers: tokens -> positions
# ---------------------------------------------------------------------


def tokens_to_positions(
    seq_tokens: torch.Tensor,
    motion_mask: torch.Tensor,
    codebook: dict,
) -> np.ndarray | None:
    """
    Convert a 1D token sequence + motion mask into a sequence of 2D positions.

    Args:
        seq_tokens: 1D LongTensor [S] of token ids for one example.
        motion_mask: 1D BoolTensor [S], True where this position is a motion token.
        codebook: dict with 'centers', 'mean', 'std', 'num_clusters'.

    Returns:
        positions: [T+1, 2] numpy array, where T = number of motion tokens.
                   positions[0] is origin (0,0); positions[t+1] is after applying
                   motion token t.
        or None if no motion tokens.
    """
    centers = codebook["centers"]  # [K, 4] normalized
    mean = codebook["mean"]        # [1, 4]
    std = codebook["std"]          # [1, 4]
    num_clusters = int(codebook["num_clusters"])

    seq_np = seq_tokens.detach().cpu().numpy()
    mask_np = motion_mask.detach().cpu().numpy().astype(bool)

    idx = np.nonzero(mask_np)[0]
    if idx.size == 0:
        return None

    tok_ids = seq_np[idx]  # [T]
    # Clamp to valid cluster range
    tok_ids = np.clip(tok_ids, 0, num_clusters - 1)

    motions_norm = centers[tok_ids]       # [T, 4]
    motions = motions_norm * std + mean   # [T, 4]
    dxdy = motions[:, :2]                 # [T, 2]

    positions = np.zeros((dxdy.shape[0] + 1, 2), dtype=np.float32)
    for t in range(dxdy.shape[0]):
        positions[t + 1] = positions[t] + dxdy[t]

    return positions


# ---------------------------------------------------------------------
# Single-sequence rollout
# ---------------------------------------------------------------------


@torch.no_grad()
def rollout_one_sequence(
    model: torch.nn.Module,
    seq: torch.Tensor,          # [S] long, on device
    loss_mask: torch.Tensor,    # [S] bool, on device (True = motion token)
    length: int,
    codebook: dict,
    prefix_motion_len: int = 10,
    horizon: int | None = None,
):
    """
    Autoregressively roll out future motion tokens for a single marginal sequence.

    Args:
        model: MiniMotionLM (decoder-only transformer).
        seq: 1D LongTensor [S] of token ids (full sequence including BOS/EOS/PAD).
        loss_mask: 1D BoolTensor [S], True at motion-token positions.
        length: effective sequence length (int) from dataset.
        codebook: motion codebook dict.
        prefix_motion_len: number of *motion tokens* to treat as prefix (teacher-forced).
        horizon: maximum number of *future motion tokens* to generate/evaluate.
                 If None, use as many as available.

    Returns:
        (ade, fde) in position space, or None if the sequence is too short.
    """
    model.eval()

    S = int(length)
    seq = seq[:S].clone()
    loss_mask = loss_mask[:S].clone()

    device = seq.device

    # Indices of motion tokens within the sequence
    motion_idx = torch.nonzero(loss_mask, as_tuple=False).squeeze(-1)  # [T]
    num_motion = int(motion_idx.numel())

    # Need at least prefix + 1 future step to make a meaningful rollout
    if num_motion <= prefix_motion_len + 1:
        return None

    # Sequence index where we start generating (the (prefix_motion_len)-th motion token)
    cutoff_idx = int(motion_idx[prefix_motion_len].item())

    gen_seq = seq.clone()

    generated = 0
    max_future_motion = num_motion - prefix_motion_len - 1  # conservatively
    if horizon is None:
        horizon_motion = max_future_motion
    else:
        horizon_motion = min(horizon, max_future_motion)

    # Loop over sequence positions, generating at motion-token positions beyond the prefix
    for pos in range(cutoff_idx, S):
        if not bool(loss_mask[pos]):
            continue

        if generated >= horizon_motion:
            break

        # Model input: all tokens up to (but not including) this position
        x = gen_seq[:pos].unsqueeze(0)  # [1, pos]
        logits = model(x)               # [1, pos, V]
        next_logits = logits[0, -1, :]  # [V]

        # Greedy decode; you can switch to sampling later if desired
        pred_id = int(torch.argmax(next_logits).item())
        gen_seq[pos] = pred_id

        generated += 1

    # Decode ground-truth and predicted sequences to positions
    pos_gt = tokens_to_positions(seq, loss_mask, codebook)
    pos_pred = tokens_to_positions(gen_seq, loss_mask, codebook)

    if pos_gt is None or pos_pred is None:
        return None

    # Positions length is (#motion_tokens + 1)
    T_gt = pos_gt.shape[0]
    T_pred = pos_pred.shape[0]
    T = min(T_gt, T_pred)

    # We only care about error *after* the prefix.
    # Motion step index t corresponds to positions[t+1].
    start_step = prefix_motion_len
    start_pos_idx = start_step + 1  # skip the prefix fully

    if start_pos_idx >= T:
        return None

    if horizon_motion is None:
        end_pos_idx = T
    else:
        end_pos_idx = min(T, start_pos_idx + horizon_motion)

    if end_pos_idx <= start_pos_idx:
        return None

    diff = pos_pred[start_pos_idx:end_pos_idx] - pos_gt[start_pos_idx:end_pos_idx]
    dists = np.linalg.norm(diff, axis=-1)

    ade = float(dists.mean())
    fde = float(dists[-1])

    return ade, fde


# ---------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=str,
        default=os.path.join(BASE_DIR, "marginal_lm_v0.npz"),
        help="Path to marginal_lm_v0.npz (JointLMDataset format).",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Path to marginal LM checkpoint (.ckpt).",
    )
    parser.add_argument(
        "--num_examples",
        type=int,
        default=100,
        help="Number of sequences to evaluate rollouts on.",
    )
    parser.add_argument(
        "--prefix_motion_len",
        type=int,
        default=10,
        help="Number of motion tokens to treat as prefix.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=30,
        help="Number of *future* motion tokens to evaluate (approx).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for iterating over the dataset (keep small).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Num DataLoader workers.",
    )

    args = parser.parse_args()

    # Resolve dataset path
    data_path = args.data
    if not os.path.isabs(data_path):
        data_path = os.path.join(os.getcwd(), data_path)

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    print(f"[rollout_eval] Using dataset: {data_path}")

    # Dataset / loader
    ds = JointLMDataset(data_path, overfit_n=None)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # Codebook
    codebook_path = os.path.join(BASE_DIR, "motion_codebook_k256.npz")
    if not os.path.exists(codebook_path):
        raise FileNotFoundError(f"Codebook not found: {codebook_path}")
    codebook = load_codebook(codebook_path)
    print(f"[rollout_eval] Loaded codebook: {codebook_path} (K={codebook['num_clusters']})")

    # Checkpoint
    ckpt_path = args.ckpt
    if not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(os.getcwd(), ckpt_path)

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"[rollout_eval] Using checkpoint: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = MotionLMModule.load_from_checkpoint(ckpt_path, map_location="cpu")
    model = module.model.to(device)
    model.eval()

    # Rollout over a subset of examples
    total_ade = 0.0
    total_fde = 0.0
    count = 0

    for i, batch in enumerate(loader):
        if count >= args.num_examples:
            break

        input_ids = batch["input_ids"][0].to(device)   # [S]
        loss_mask = batch["loss_mask"][0].to(device)   # [S]
        length = int(batch["length"][0].item())

        res = rollout_one_sequence(
            model=model,
            seq=input_ids,
            loss_mask=loss_mask,
            length=length,
            codebook=codebook,
            prefix_motion_len=args.prefix_motion_len,
            horizon=args.horizon,
        )

        if res is None:
            continue

        ade, fde = res
        total_ade += ade
        total_fde += fde
        count += 1

    if count == 0:
        print("[rollout_eval] No valid sequences evaluated (too short or empty).")
        return

    mean_ade = total_ade / count
    mean_fde = total_fde / count

    print(f"[rollout_eval] Evaluated {count} sequences "
          f"(prefix_motion_len={args.prefix_motion_len}, horizon={args.horizon})")
    print(f"[rollout_eval] Mean ADE: {mean_ade:.3f} (position units, e.g. meters)")
    print(f"[rollout_eval] Mean FDE: {mean_fde:.3f} (position units, e.g. meters)")


if __name__ == "__main__":
    main()
