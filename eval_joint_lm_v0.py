
# eval_joint_lm_v0.py
#
# Evaluation / visualization script for the joint multi-agent Motion LM v0.
# This version is designed to be robust to configuration drift between
# dataset-building and training by:
#   1) inferring model dimensions from the checkpoint
#   2) truncating evaluation sequences to the checkpoint's positional length
#      to avoid "Sequence length exceeds max_seq_len" failures
#
# It produces:
#   - teacher-forced token accuracy for one scenario
#   - a teacher-forced decode plot (GT vs Pred) for a small number of agents
#
# Usage:
#   cd ~/waymo
#   python eval_joint_lm_v0.py
#   python eval_joint_lm_v0.py --ckpt <path.ckpt> --scenario_id <id>
#   python eval_joint_lm_v0.py --plot_agents 6 --token_window 60
#
# Notes:
#   - This script assumes the existence of:
#       motion_preproc.py  (scenario_to_trajectories, DATA_DIR, BASE_DIR)
#       motion_tokens.py   (load_codebook, tokenize_scenario)
#       config_v0.py       (optional: TRAIN_SHARDS, CODEBOOK_PATH, NUM_CLUSTERS, MAX_AGENTS, TOKEN_WINDOW)
#   - If config_v0 is not present or missing fields, CLI defaults are used.


import re
import os
import glob
import argparse
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import tensorflow as tf
import torch
import torch.nn as nn
import torch.nn.functional as F

from waymo_open_dataset.protos import scenario_pb2

# Project imports
from motion_preproc import (
    BASE_DIR,
    DATA_DIR,
    scenario_to_trajectories,
)
from motion_tokens import (
    load_codebook,
    tokenize_scenario,
)

# -----------------------------
# Optional config import
# -----------------------------
try:
    import config_v0 as cfg0
except Exception:
    cfg0 = None


# --------------------------------------------------------------------------------------
# Model definition (must match train_joint_lm_v0.py)
# --------------------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        # x: [B, S, D]
        B, S, D = x.shape
        attn_mask = torch.triu(torch.ones(S, S, device=x.device, dtype=torch.bool), diagonal=1)
        out, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)
        return self.drop(out)


class MLP(nn.Module):
    def __init__(self, d_model: int, dropout: float, expansion: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(d_model, expansion * d_model)
        self.fc2 = nn.Linear(expansion * d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniMotionLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, n_heads, dropout) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor):
        # input_ids: [B, S]
        B, S = input_ids.shape

        # Hard safety check; callers should truncate to max_seq_len.
        if S > self.max_seq_len:
            raise ValueError(f"Sequence length {S} exceeds max_seq_len {self.max_seq_len}")

        pos = torch.arange(0, S, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        x = self.drop(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.ln_f(x)
        logits = self.head(x)
        return logits


# --------------------------------------------------------------------------------------
# Joint sequence utilities (mirrors build_joint_lm_dataset.py)
# --------------------------------------------------------------------------------------

def make_special_ids(num_clusters: int) -> Dict[str, int]:
    pad = num_clusters
    bos = num_clusters + 1
    eos = num_clusters + 2
    agent_start = num_clusters + 3
    agent_end = num_clusters + 4
    return {
        "PAD": pad,
        "BOS": bos,
        "EOS": eos,
        "AGENT_START": agent_start,
        "AGENT_END": agent_end,
        "VOCAB_SIZE": num_clusters + 5,
    }


def build_joint_sequence_with_map(
    tokens_2d: np.ndarray,      # [N, L] int32, -1 invalid
    valid_2d: np.ndarray,       # [N, L] bool
    special: Dict[str, int],
    token_window: int,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, int]]]:
    """
    Same format as v0 builder, but also returns a mapping list:
      map_entries: (agent_idx, t_idx, seq_pos)
    where seq_pos points to the position of the motion token *in the sequence*.
    """
    N, L = tokens_2d.shape
    W = min(token_window, L)

    seq: List[int] = [special["BOS"]]
    loss_mask: List[bool] = [False]
    map_entries: List[Tuple[int, int, int]] = []

    for a in range(N):
        seq.append(special["AGENT_START"])
        loss_mask.append(False)

        for t in range(W):
            seq_pos = len(seq)  # position we are about to append
            if valid_2d[a, t] and tokens_2d[a, t] >= 0:
                seq.append(int(tokens_2d[a, t]))
                loss_mask.append(True)
                map_entries.append((a, t, seq_pos))
            else:
                seq.append(special["PAD"])
                loss_mask.append(False)

        seq.append(special["AGENT_END"])
        loss_mask.append(False)

    seq.append(special["EOS"])
    loss_mask.append(False)

    return (
        np.array(seq, dtype=np.int32),
        np.array(loss_mask, dtype=bool),
        map_entries,
    )


# --------------------------------------------------------------------------------------
# TFRecord helpers
# --------------------------------------------------------------------------------------

def list_scenario_files_from_config_or_disk(
    data_dir: str,
    pattern: str,
) -> List[str]:
    # Prefer explicit shard list from config_v0 if present.
    if cfg0 is not None and hasattr(cfg0, "TRAIN_SHARDS"):
        shards = []
        for p in getattr(cfg0, "TRAIN_SHARDS"):
            # Support relative entries
            if os.path.isabs(p):
                shards.append(p)
            else:
                shards.append(os.path.join(data_dir, p))
        existing = [p for p in shards if os.path.exists(p)]
        print(f"[eval] Using TRAIN_SHARDS from config_v0")
        print(f"[eval] Found {len(existing)} / {len(shards)} shards on disk")
        return existing

    files = sorted(glob.glob(os.path.join(data_dir, pattern)))
    print(f"[eval] Found {len(files)} shards in {data_dir}")
    return files


def iterate_scenarios_in_shard(shard_path: str, max_scenarios: Optional[int] = None):
    dataset = tf.data.TFRecordDataset(shard_path, compression_type="")
    for i, data in enumerate(dataset):
        if max_scenarios is not None and i >= max_scenarios:
            break
        scn = scenario_pb2.Scenario()
        scn.ParseFromString(data.numpy())
        yield scn


def find_scenario_by_id(files: List[str], scenario_id: str, max_scenarios_per_shard: int = 256):
    for shard_i, shard in enumerate(files):
        for scn in iterate_scenarios_in_shard(shard, max_scenarios=max_scenarios_per_shard):
            if scn.scenario_id == scenario_id:
                return scn
    return None


# --------------------------------------------------------------------------------------
# Checkpoint introspection
# --------------------------------------------------------------------------------------

def _strip_lightning_prefix(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    new_state = {}
    for k, v in state.items():
        if k.startswith("model."):
            new_state[k[len("model."):]] = v
        else:
            new_state[k] = v
    return new_state


def infer_model_hparams_from_state(state: Dict[str, torch.Tensor], num_clusters: int) -> Dict[str, Any]:
    """
    Infer d_model, vocab_size, max_seq_len, n_layers from checkpoint.
    n_heads cannot be inferred exactly; choose a reasonable divisor of d_model.
    """
    st = _strip_lightning_prefix(state)

    if "tok_emb.weight" not in st or "pos_emb.weight" not in st:
        raise RuntimeError("Checkpoint missing expected keys (tok_emb.weight / pos_emb.weight).")

    vocab_size = int(st["tok_emb.weight"].shape[0])
    d_model = int(st["tok_emb.weight"].shape[1])
    max_seq_len = int(st["pos_emb.weight"].shape[0])

    # Count layers by presence of blocks.{i}.ln1.weight
    layer_ids = []
    for k in st.keys():
        m = re.match(r"blocks\.(\d+)\.ln1\.weight", k)
        if m:
            layer_ids.append(int(m.group(1)))
    n_layers = max(layer_ids) + 1 if layer_ids else 4

    # Choose n_heads as largest common default that divides d_model.
    for cand in [8, 4, 2, 1, 16, 12, 6, 3]:
        if cand > 0 and d_model % cand == 0:
            n_heads = cand
            break
    else:
        n_heads = 1

    # Special ids derived from num_clusters should align with vocab size.
    # We do not hard-fail if they mismatch but warn.
    special = make_special_ids(num_clusters)
    expected_vocab = special["VOCAB_SIZE"]
    if expected_vocab != vocab_size:
        print(f"[eval][warn] Vocab size mismatch: checkpoint vocab={vocab_size}, "
              f"expected from num_clusters={num_clusters} -> {expected_vocab}. "
              f"Proceeding with checkpoint vocab.")

    return {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "max_seq_len": max_seq_len,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "special": special,
        "state_stripped": st,
    }


def load_model_from_checkpoint(
    ckpt_path: str,
    num_clusters: int,
    pad_id: int,
    dropout: float = 0.1,
) -> Tuple[MiniMotionLM, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)

    info = infer_model_hparams_from_state(state, num_clusters=num_clusters)

    model = MiniMotionLM(
        vocab_size=info["vocab_size"],
        max_seq_len=info["max_seq_len"],
        d_model=info["d_model"],
        n_layers=info["n_layers"],
        n_heads=info["n_heads"],
        dropout=dropout,
        pad_id=pad_id,
    )

    # Load only matching keys strictly (shapes should match because we inferred dims)
    missing, unexpected = model.load_state_dict(info["state_stripped"], strict=False)
    if missing:
        print(f"[eval][warn] Missing keys in checkpoint load (showing up to 10): {missing[:10]}")
    if unexpected:
        print(f"[eval][warn] Unexpected keys in checkpoint load (showing up to 10): {unexpected[:10]}")

    model.eval()
    return model, info


# --------------------------------------------------------------------------------------
# Teacher-forced accuracy
# --------------------------------------------------------------------------------------

@torch.no_grad()
def teacher_forced_accuracy(
    model: MiniMotionLM,
    seq: np.ndarray,           # [S]
    loss_mask: np.ndarray,     # [S]
) -> float:
    """
    Compute next-token accuracy only on positions where the label is a motion token.
    """
    input_ids = torch.from_numpy(seq[None, :].astype(np.int64))
    loss_mask_t = torch.from_numpy(loss_mask[None, :].astype(np.bool_))

    x = input_ids[:, :-1]
    y = input_ids[:, 1:]
    label_mask = loss_mask_t[:, 1:]  # label positions

    logits = model(x)  # [1, S-1, V]
    pred = torch.argmax(logits, dim=-1)

    m = label_mask
    if m.any():
        correct = (pred[m] == y[m]).float().mean().item()
        return float(correct)
    return 0.0


# --------------------------------------------------------------------------------------
# Plotting helpers
# --------------------------------------------------------------------------------------

def decode_token_to_motion(token_id: int, codebook: Dict[str, Any]) -> np.ndarray:
    """
    Convert token id -> motion vector in original space: [dx, dy, d_heading, speed_next].
    """
    centers = codebook["centers"]  # [K, 4] normalized
    mean = codebook["mean"]        # [1, 4]
    std = codebook["std"]          # [1, 4]

    c = centers[token_id]  # [4]
    motion = c * std.reshape(-1) + mean.reshape(-1)
    return motion.astype(np.float32)


def integrate_dxdy(start_xy: np.ndarray, dxdy: np.ndarray) -> np.ndarray:
    """
    start_xy: [2]
    dxdy: [W, 2]
    returns positions: [W+1, 2]
    """
    pts = [start_xy.astype(np.float32)]
    cur = start_xy.astype(np.float32).copy()
    for d in dxdy:
        cur = cur + d.astype(np.float32)
        pts.append(cur.copy())
    return np.stack(pts, axis=0)


def make_teacher_forced_pred_tokens(
    model: MiniMotionLM,
    seq: np.ndarray,                 # [S]
    loss_mask: np.ndarray,           # [S]
) -> np.ndarray:
    """
    Run teacher-forced logits and return per-position predicted token ids for seq[1:].
    Output is length S, with pred[pos] meaningful for pos>=1.
    """
    with torch.no_grad():
        input_ids = torch.from_numpy(seq[None, :].astype(np.int64))
        x = input_ids[:, :-1]
        logits = model(x)  # [1, S-1, V]
        pred_next = torch.argmax(logits, dim=-1).cpu().numpy()[0]  # [S-1]

    pred_full = np.full_like(seq, fill_value=-1)
    pred_full[1:] = pred_next
    return pred_full


def plot_teacher_forced_decode(
    out_path: str,
    scenario_id: str,
    xy: np.ndarray,                 # [N, T, 2]
    valid: np.ndarray,              # [N, T]
    map_entries: List[Tuple[int, int, int]],
    seq: np.ndarray,                # [S]
    pred_full: np.ndarray,          # [S]
    codebook: Dict[str, Any],
    special: Dict[str, int],
    token_window: int,
    plot_agents: int = 6,
):
    """
    Build per-agent predicted dxdy for the first token_window steps from teacher-forced predictions
    and plot GT vs Pred trajectories.
    """
    import matplotlib.pyplot as plt

    N = xy.shape[0]
    A = min(plot_agents, N)

    # Build per-agent predicted token grid initialized to PAD/invalid
    W = token_window
    pred_tokens = np.full((A, W), -1, dtype=np.int32)
    gt_tokens = np.full((A, W), -1, dtype=np.int32)

    # Fill from map entries if within first A agents and W steps
    # map entry points to the position where the *input* token sits in seq.
    # The predicted next-token for that position is at pred_full[pos+1].
    seq_len = seq.shape[0]

    for (a, t, pos) in map_entries:
        if a >= A or t >= W:
            continue
        if pos < 0 or pos >= seq_len:
            continue
        gt_tokens[a, t] = int(seq[pos])

        # The model predicts the token at position pos+1 given context up to pos.
        if pos + 1 < seq_len:
            pred_tok = int(pred_full[pos + 1])
            # Filter out special tokens; treat as invalid
            if pred_tok < special["PAD"]:
                pred_tokens[a, t] = pred_tok

    # Prepare plot
    plt.figure(figsize=(8, 8))
    plt.title(f"Teacher-forced decode vs GT\nScenario {scenario_id}")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.grid(True)

    for a in range(A):
        # Determine a usable start index in GT based on validity.
        # We'll use time 0 as the start for visualization.
        start_xy = xy[a, 0]
        # GT positions for W steps (need W+1 points)
        gt_xy = xy[a, :W+1]

        # Build predicted dxdy from tokens
        dxdy_list = []
        for t in range(W):
            tok = pred_tokens[a, t]
            if tok >= 0:
                motion = decode_token_to_motion(tok, codebook)
                dxdy_list.append(motion[:2])
            else:
                # If invalid, use zero motion to avoid explosive drift
                dxdy_list.append(np.zeros((2,), dtype=np.float32))
        dxdy_arr = np.stack(dxdy_list, axis=0)
        pred_xy = integrate_dxdy(start_xy, dxdy_arr)

        # Plot
        plt.plot(gt_xy[:, 0], gt_xy[:, 1], linewidth=1.5, label=f"GT A{a}")
        plt.plot(pred_xy[:, 0], pred_xy[:, 1], linewidth=3.0, alpha=0.8, label=f"Pred A{a}")

        # Mark start
        plt.scatter([gt_xy[0, 0]], [gt_xy[0, 1]], s=30)

        # Annotate agent label near start
        plt.text(gt_xy[0, 0], gt_xy[0, 1], f"A{a}", fontsize=9)

    # Clean legend
    plt.legend(loc="best", fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DATA_DIR)
    parser.add_argument("--pattern", type=str, default="training_20s.tfrecord-*")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--codebook", type=str, default=None)

    parser.add_argument("--scenario_id", type=str, default=None)
    parser.add_argument("--max_scenarios_per_shard", type=int, default=256)

    parser.add_argument("--num_clusters", type=int, default=256)
    parser.add_argument("--max_agents", type=int, default=32)
    parser.add_argument("--token_window", type=int, default=None)
    parser.add_argument("--plot_agents", type=int, default=6)

    args = parser.parse_args()

    # -----------------------------
    # Resolve config-driven defaults
    # -----------------------------
    if cfg0 is not None:
        if hasattr(cfg0, "NUM_CLUSTERS"):
            args.num_clusters = int(getattr(cfg0, "NUM_CLUSTERS"))
        if hasattr(cfg0, "MAX_AGENTS"):
            args.max_agents = int(getattr(cfg0, "MAX_AGENTS"))
        if args.token_window is None and hasattr(cfg0, "TOKEN_WINDOW"):
            args.token_window = int(getattr(cfg0, "TOKEN_WINDOW"))
        if args.codebook is None and hasattr(cfg0, "CODEBOOK_PATH"):
            args.codebook = str(getattr(cfg0, "CODEBOOK_PATH"))

    if args.token_window is None:
        # Safe fallback: use full token length from tokenizer output
        args.token_window = 197

    # Codebook path default
    if args.codebook is None:
        args.codebook = os.path.join(BASE_DIR, f"motion_codebook_k{args.num_clusters}.npz")

    # Checkpoint default: pick best/most recent in checkpoints_joint_lm_v0
    if args.ckpt is None:
        ckpt_dir = os.path.join(os.getcwd(), "checkpoints_joint_lm_v0")
        if os.path.isdir(ckpt_dir):
            cands = sorted(glob.glob(os.path.join(ckpt_dir, "*.ckpt")))
            args.ckpt = cands[-1] if cands else None

    if args.ckpt is None or not os.path.exists(args.ckpt):
        raise FileNotFoundError("No checkpoint provided/found. Use --ckpt path/to.ckpt")

    if not os.path.exists(args.codebook):
        raise FileNotFoundError(f"Missing codebook: {args.codebook}")

    codebook = load_codebook(args.codebook)
    special = make_special_ids(args.num_clusters)
    pad_id = special["PAD"]

    # -----------------------------
    # Load scenario
    # -----------------------------
    files = list_scenario_files_from_config_or_disk(args.data_dir, args.pattern)
    if not files:
        raise RuntimeError("No TFRecord shards found for evaluation.")

    scn = None
    if args.scenario_id:
        scn = find_scenario_by_id(files, args.scenario_id, max_scenarios_per_shard=args.max_scenarios_per_shard)
        if scn is None:
            raise RuntimeError(f"Scenario id {args.scenario_id} not found (searched limited slices).")
    else:
        # Default: first scenario from first shard
        scn = next(iterate_scenarios_in_shard(files[0], max_scenarios=1))

    scenario_id = scn.scenario_id
    print(f"\n[eval] Scenario {scenario_id}")

    # -----------------------------
    # Tokenize scenario
    # -----------------------------
    tok_out = tokenize_scenario(
        scn,
        codebook=codebook,
        use_tracks_to_predict=True,
        include_ego=True,
        max_agents=args.max_agents,
    )

    tokens = tok_out["tokens"]         # [N, L]
    valid_step = tok_out["valid_step"] # [N, L]

    # Build joint sequence with mapping
    seq, loss_mask, map_entries = build_joint_sequence_with_map(
        tokens_2d=tokens,
        valid_2d=valid_step,
        special=special,
        token_window=args.token_window,
    )

    # -----------------------------
    # Load model inferred from checkpoint
    # -----------------------------
    print(f"[eval] Using checkpoint: {args.ckpt}")
    model, info = load_model_from_checkpoint(
        args.ckpt,
        num_clusters=args.num_clusters,
        pad_id=pad_id,
        dropout=0.1,
    )

    ckpt_max_len = info["max_seq_len"]

    # -----------------------------
    # Truncate sequence if needed to match checkpoint positional length
    # -----------------------------
    if seq.shape[0] > ckpt_max_len:
        print(f"[eval][warn] Built sequence length {seq.shape[0]} exceeds checkpoint max_seq_len {ckpt_max_len}.")
        print(f"[eval] Truncating sequence/mask/map to {ckpt_max_len} for evaluation fidelity.")
        # Truncate seq + mask
        seq = seq[:ckpt_max_len]
        loss_mask = loss_mask[:ckpt_max_len]
        # Filter map entries to only those still inside truncated sequence
        map_entries = [(a, t, pos) for (a, t, pos) in map_entries if pos < ckpt_max_len - 1]

    # -----------------------------
    # Teacher-forced accuracy
    # -----------------------------
    acc = teacher_forced_accuracy(model, seq, loss_mask)
    print(f"[eval] Teacher-forced token accuracy (sample): {acc:.4f}")

    # -----------------------------
    # Teacher-forced decode plot
    # -----------------------------
    traj = scenario_to_trajectories(
        scn,
        use_tracks_to_predict=True,
        include_ego=True,
        max_agents=args.max_agents,
    )
    xy = traj["xy"]        # [N, T, 2]
    valid = traj["valid"]  # [N, T]
    # Derive a safe W from token_window and available trajectory length
    W = min(args.token_window, xy.shape[1] - 1)

    # Compute teacher-forced predicted next tokens for full sequence
    pred_full = make_teacher_forced_pred_tokens(model, seq, loss_mask)

    plot_path = os.path.join(BASE_DIR, f"eval_teacher_forced_{scenario_id}.png")
    plot_teacher_forced_decode(
        out_path=plot_path,
        scenario_id=scenario_id,
        xy=xy,
        valid=valid,
        map_entries=map_entries,
        seq=seq,
        pred_full=pred_full,
        codebook=codebook,
        special=special,
        token_window=W,
        plot_agents=args.plot_agents,
    )
    print(f"[eval] Saved plot: {plot_path}")


if __name__ == "__main__":
    main()
