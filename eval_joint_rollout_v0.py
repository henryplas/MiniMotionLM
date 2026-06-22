# eval_joint_rollout_v0.py
#
# Autoregressive rollout evaluation for the JOINT Motion LM.
#
# What it does:
#   - Loads joint_lm_v0.npz (multi-agent LM dataset).
#   - Reads AGENT_START / AGENT_END ids from the NPZ.
#   - Loads a JOINT checkpoint (e.g., epoch=09, train_loss=0.9221).
#   - For a subset of sequences:
#       * Selects a single agent segment with enough motion tokens.
#       * Uses the first K motion tokens of that agent as prefix (teacher-forced).
#       * Autoregressively generates future motion tokens for that agent only,
#         keeping all other agents' tokens at ground truth.
#       * Decodes both GT and predicted tokens for that agent to 2D positions.
#       * Computes ADE and FDE over the rollout horizon.
#
# Usage (from waymo project root):
#   python eval_joint_rollout_v0.py \
#       --data joint_lm_v0.npz \
#       --ckpt checkpoints_joint_lm_v0/minimotionlm-epoch=09-train_loss_epoch=0.9221.ckpt \
#       --num_examples 100 \
#       --prefix_motion_len 10 \
#       --horizon 30

import os
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from train_joint_lm_v0 import JointLMDataset, MotionLMModule
from motion_tokens import load_codebook
from motion_preproc import BASE_DIR


# ---------------------------------------------------------------------
# Shared helper: tokens -> positions for a chosen motion mask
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
        motion_mask: 1D BoolTensor [S], True where this position is a motion token
                     for the chosen agent.
        codebook: dict with 'centers', 'mean', 'std', 'num_clusters'.

    Returns:
        positions: [T+1, 2] numpy array, where T = number of motion tokens.
                   positions[0] is origin (0,0); positions[t+1] is after applying
                   motion token t in sequence order.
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
    tok_ids = np.clip(tok_ids, 0, num_clusters - 1)

    motions_norm = centers[tok_ids]       # [T, 4]
    motions = motions_norm * std + mean   # [T, 4]
    dxdy = motions[:, :2]                 # [T, 2]

    positions = np.zeros((dxdy.shape[0] + 1, 2), dtype=np.float32)
    for t in range(dxdy.shape[0]):
        positions[t + 1] = positions[t] + dxdy[t]

    return positions


# ---------------------------------------------------------------------
# Parse joint sequence into agent motion indices
# ---------------------------------------------------------------------


def extract_agent_motion_indices(
    seq: torch.Tensor,
    loss_mask: torch.Tensor,
    agent_start_id: int,
    agent_end_id: int,
) -> list[list[int]]:
    """
    For a JOINT sequence, return a list of agents, where each agent is
    represented by the list of sequence indices that are motion tokens
    for that agent.

    The sequence format is:

      BOS
      AGENT_START
        [motion tokens + PADs]
      AGENT_END
      AGENT_START
        ...
      AGENT_END
      ...
      EOS

    loss_mask is True only at motion-token positions (never at special tokens).
    """
    seq_np = seq.detach().cpu().numpy().tolist()
    mask_np = loss_mask.detach().cpu().numpy().astype(bool)

    agents: list[list[int]] = []
    current: list[int] = []
    in_agent = False

    for i, tok in enumerate(seq_np):
        if tok == agent_start_id:
            # Close previous agent if any
            if in_agent and current:
                agents.append(current)
            in_agent = True
            current = []
        elif tok == agent_end_id:
            if in_agent and current:
                agents.append(current)
            in_agent = False
            current = []
        else:
            if in_agent and mask_np[i]:
                current.append(i)

    # Edge case: if sequence ends while still "in_agent"
    if in_agent and current:
        agents.append(current)

    return agents


def pick_agent_indices(
    seq: torch.Tensor,
    loss_mask: torch.Tensor,
    agent_start_id: int,
    agent_end_id: int,
    prefix_motion_len: int,
) -> torch.Tensor | None:
    """
    Choose one agent's motion indices with enough tokens (prefix + at least 1 future).
    Returns a 1D LongTensor of indices, or None if none qualify.
    """
    agents = extract_agent_motion_indices(seq, loss_mask, agent_start_id, agent_end_id)

    for seg in agents:
        if len(seg) > prefix_motion_len + 1:
            return torch.tensor(seg, device=seq.device, dtype=torch.long)

    return None


# ---------------------------------------------------------------------
# Single-sequence rollout for one agent in the joint sequence
# ---------------------------------------------------------------------


@torch.no_grad()
def rollout_one_joint_sequence(
    model: torch.nn.Module,
    seq: torch.Tensor,          # [S] long, on device
    loss_mask: torch.Tensor,    # [S] bool, on device
    length: int,
    agent_indices: torch.Tensor,  # [T] motion positions for chosen agent
    codebook: dict,
    prefix_motion_len: int = 10,
    horizon: int | None = None,
):
    """
    Autoregressively roll out future motion tokens for ONE agent in a JOINT sequence.

    We:
      - Keep all other tokens (other agents, special tokens) at ground truth.
      - Only overwrite this agent's motion tokens beyond the prefix.

    Returns:
        (ade, fde) in position space, or None if the sequence is too short.
    """
    model.eval()

    S = int(length)
    seq = seq[:S].clone()
    loss_mask = loss_mask[:S].clone()

    # Filter agent indices to be within [0, S)
    motion_idx = agent_indices[agent_indices < S]
    num_motion = int(motion_idx.numel())
    if num_motion <= prefix_motion_len + 1:
        return None

    gen_seq = seq.clone()

    max_future_motion = num_motion - prefix_motion_len - 1
    if max_future_motion <= 0:
        return None

    if horizon is None:
        horizon_motion = max_future_motion
    else:
        horizon_motion = min(horizon, max_future_motion)

    # Autoregressively generate for this agent only
    generated = 0
    for t_idx in range(prefix_motion_len, prefix_motion_len + horizon_motion):
        pos = int(motion_idx[t_idx].item())
        if pos >= S:
            break

        # Context is everything up to this position, including previously
        # generated tokens for this agent.
        x = gen_seq[:pos].unsqueeze(0)  # [1, pos]
        logits = model(x)               # [1, pos, V]
        next_logits = logits[0, -1, :]  # [V]

        pred_id = int(torch.argmax(next_logits).item())
        gen_seq[pos] = pred_id

        generated += 1

    if generated == 0:
        return None

    # Build an agent-specific motion mask
    agent_mask = torch.zeros_like(loss_mask, dtype=torch.bool)
    agent_mask[motion_idx] = True

    # Decode ground truth and predicted positions for THIS agent
    pos_gt = tokens_to_positions(seq, agent_mask, codebook)
    pos_pred = tokens_to_positions(gen_seq, agent_mask, codebook)

    if pos_gt is None or pos_pred is None:
        return None

    T_gt = pos_gt.shape[0]
    T_pred = pos_pred.shape[0]
    T = min(T_gt, T_pred)

    # Positions index t+1 corresponds to motion step t.
    # We only care after the prefix.
    start_step = prefix_motion_len
    start_pos_idx = start_step + 1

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
        default=os.path.join(BASE_DIR, "joint_lm_v0.npz"),
        help="Path to joint_lm_v0.npz (JOINT LM dataset).",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Path to JOINT LM checkpoint (.ckpt).",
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
        help="Number of motion tokens to treat as prefix for the chosen agent.",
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

    print(f"[joint_rollout] Using dataset: {data_path}")

    # Load NPZ metadata for special token ids
    meta = np.load(data_path, allow_pickle=True)
    if "agent_start_id" not in meta or "agent_end_id" not in meta:
        raise RuntimeError("joint_lm_v0.npz is missing agent_start_id/agent_end_id.")

    agent_start_id = int(meta["agent_start_id"][0])
    agent_end_id = int(meta["agent_end_id"][0])

    print(f"[joint_rollout] agent_start_id={agent_start_id}, agent_end_id={agent_end_id}")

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
    print(f"[joint_rollout] Loaded codebook: {codebook_path} (K={codebook['num_clusters']})")

    # Checkpoint
    ckpt_path = args.ckpt
    if not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(os.getcwd(), ckpt_path)

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"[joint_rollout] Using checkpoint: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = MotionLMModule.load_from_checkpoint(ckpt_path, map_location="cpu")
    model = module.model.to(device)
    model.eval()

    total_ade = 0.0
    total_fde = 0.0
    count = 0

    for i, batch in enumerate(loader):
        if count >= args.num_examples:
            break

        input_ids = batch["input_ids"][0].to(device)   # [S]
        loss_mask = batch["loss_mask"][0].to(device)   # [S]
        length = int(batch["length"][0].item())

        # Pick a single agent in this joint sequence
        agent_indices = pick_agent_indices(
            input_ids,
            loss_mask,
            agent_start_id,
            agent_end_id,
            prefix_motion_len=args.prefix_motion_len,
        )

        if agent_indices is None:
            continue

        res = rollout_one_joint_sequence(
            model=model,
            seq=input_ids,
            loss_mask=loss_mask,
            length=length,
            agent_indices=agent_indices,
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
        print("[joint_rollout] No valid sequences evaluated (too short or empty).")
        return

    mean_ade = total_ade / count
    mean_fde = total_fde / count

    print(f"[joint_rollout] Evaluated {count} joint sequences "
          f"(prefix_motion_len={args.prefix_motion_len}, horizon={args.horizon})")
    print(f"[joint_rollout] Mean ADE: {mean_ade:.3f} (position units, e.g. meters)")
    print(f"[joint_rollout] Mean FDE: {mean_fde:.3f} (position units, e.g. meters)")


if __name__ == "__main__":
    main()
