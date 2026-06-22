# build_marginal_lm_dataset.py
#
# Builds a marginal (single-agent) LM dataset from Waymo scenarios.
# Each training example = ONE agent's motion-token window.
#
# Output NPZ fields mirror the joint dataset:
#   input_ids, loss_mask, lengths, scenario_ids, agent_slot_indices,
#   vocab_size, num_clusters, token_window, max_agents, pad_id, bos_id,
#   eos_id, agent_start_id, agent_end_id
#
# Usage:
#   cd ~/waymo
#   python build_marginal_lm_dataset.py

import os
import glob
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple

import numpy as np
import tensorflow as tf

from waymo_open_dataset.protos import scenario_pb2

from motion_tokens import load_codebook, tokenize_scenario
from motion_preproc import BASE_DIR, DATA_DIR

# Try to use frozen config when available
try:
    import config_v0 as cfg
except Exception:
    cfg = None


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------

@dataclass
class BuildMarginalConfig:
    # Data scan
    pattern: str = "training_20s.tfrecord-*"
    max_scenarios_per_shard: int = 64
    max_total_examples: int = 2000  # marginal yields many examples

    # Tokenization
    num_clusters: int = 256
    max_agents: int = 32

    # Sequence design
    token_window: int = 197  # default to full T-1 for 20s data

    # Filtering
    min_valid_tokens_per_agent: int = 8

    # Output
    out_name: str = "marginal_lm_v0.npz"


def _cfg_get(name: str, default):
    if cfg is None:
        return default
    return getattr(cfg, name, default)


# --------------------------------------------------------------------------------------
# TFRecord helpers
# --------------------------------------------------------------------------------------

def list_scenario_files(data_dir: str = DATA_DIR, pattern: str = "training_20s.tfrecord-*") -> List[str]:
    # Prefer explicit shard list from config for reproducibility
    train_shards = _cfg_get("TRAIN_SHARDS", None)
    if train_shards:
        existing = [p for p in train_shards if os.path.exists(p)]
        print(f"[build_marginal_lm_dataset] Using TRAIN_SHARDS from config_v0")
        print(f"[build_marginal_lm_dataset] Found {len(existing)} / {len(train_shards)} shards on disk")
        return existing

    files = sorted(glob.glob(os.path.join(data_dir, pattern)))
    print(f"[build_marginal_lm_dataset] Found {len(files)} shards in {data_dir}")
    return files


def iterate_scenarios_in_shard(shard_path: str, max_scenarios: int = None):
    dataset = tf.data.TFRecordDataset(shard_path, compression_type="")
    for i, data in enumerate(dataset):
        if max_scenarios is not None and i >= max_scenarios:
            break
        scn = scenario_pb2.Scenario()
        scn.ParseFromString(data.numpy())
        yield scn


# --------------------------------------------------------------------------------------
# Special IDs and marginal sequence format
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


def build_marginal_sequence(
    tokens_1d: np.ndarray,   # [L] int32, -1 invalid
    valid_1d: np.ndarray,    # [L] bool
    special: Dict[str, int],
    token_window: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Marginal sequence:
      BOS
      AGENT_START
      tokens[:W] with invalid -> PAD
      AGENT_END
      EOS

    loss_mask True only for real motion tokens (label positions).
    """
    L = tokens_1d.shape[0]
    W = min(token_window, L)

    seq: List[int] = [special["BOS"], special["AGENT_START"]]
    loss_mask: List[bool] = [False, False]

    for t in range(W):
        if valid_1d[t] and tokens_1d[t] >= 0:
            seq.append(int(tokens_1d[t]))
            loss_mask.append(True)
        else:
            seq.append(special["PAD"])
            loss_mask.append(False)

    seq.append(special["AGENT_END"])
    loss_mask.append(False)

    seq.append(special["EOS"])
    loss_mask.append(False)

    return np.array(seq, dtype=np.int32), np.array(loss_mask, dtype=bool)


# --------------------------------------------------------------------------------------
# Dataset build
# --------------------------------------------------------------------------------------

def build_dataset(cfgm: BuildMarginalConfig) -> str:
    # Pull frozen defaults if present
    cfgm.num_clusters = _cfg_get("NUM_CLUSTERS", cfgm.num_clusters)
    cfgm.max_agents = _cfg_get("MAX_AGENTS", cfgm.max_agents)
    cfgm.token_window = _cfg_get("TOKEN_WINDOW", cfgm.token_window)

    codebook_path = _cfg_get(
        "CODEBOOK_PATH",
        os.path.join(BASE_DIR, f"motion_codebook_k{cfgm.num_clusters}.npz"),
    )

    if not os.path.exists(codebook_path):
        raise FileNotFoundError(
            f"Missing codebook: {codebook_path}. "
            f"Run motion_codebook.py first."
        )

    codebook = load_codebook(codebook_path)
    special = make_special_ids(cfgm.num_clusters)

    files = list_scenario_files(pattern=cfgm.pattern)
    if not files:
        raise RuntimeError("No TFRecord shards found.")

    sequences: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    lengths: List[int] = []
    scenario_ids: List[str] = []
    agent_slot_indices: List[int] = []

    total_examples = 0

    for shard_i, shard in enumerate(files):
        print(f"[build_marginal_lm_dataset] Reading shard {shard_i}: {shard}")

        for scn in iterate_scenarios_in_shard(shard, max_scenarios=cfgm.max_scenarios_per_shard):
            out = tokenize_scenario(
                scn,
                codebook=codebook,
                use_tracks_to_predict=True,
                include_ego=True,
                max_agents=cfgm.max_agents,
            )

            tokens_2d = out["tokens"]         # [N, L]
            valid_2d = out["valid_step"]      # [N, L]
            N, L = tokens_2d.shape

            # Each agent becomes an example (if it has enough valid tokens)
            for a in range(N):
                n_valid = int(valid_2d[a].sum())
                if n_valid < cfgm.min_valid_tokens_per_agent:
                    continue

                seq, loss_mask = build_marginal_sequence(
                    tokens_1d=tokens_2d[a],
                    valid_1d=valid_2d[a],
                    special=special,
                    token_window=cfgm.token_window,
                )

                sequences.append(seq)
                masks.append(loss_mask)
                lengths.append(int(seq.shape[0]))
                scenario_ids.append(out["scenario_id"])
                agent_slot_indices.append(a)

                total_examples += 1
                if total_examples >= cfgm.max_total_examples:
                    break

            if total_examples >= cfgm.max_total_examples:
                break

        if total_examples >= cfgm.max_total_examples:
            break

    if total_examples == 0:
        raise RuntimeError("No marginal examples built. Check filters.")

    max_len = max(s.shape[0] for s in sequences)
    print(f"[build_marginal_lm_dataset] Built {total_examples} examples; max_len={max_len}")

    pad_id = special["PAD"]

    input_ids = np.full((total_examples, max_len), pad_id, dtype=np.int32)
    loss_masks = np.zeros((total_examples, max_len), dtype=bool)
    lengths_arr = np.array(lengths, dtype=np.int32)

    for i, (seq, mask) in enumerate(zip(sequences, masks)):
        Ls = seq.shape[0]
        input_ids[i, :Ls] = seq
        loss_masks[i, :Ls] = mask

    out_path = os.path.join(BASE_DIR, cfgm.out_name)
    np.savez(
        out_path,
        input_ids=input_ids,
        loss_mask=loss_masks,
        lengths=lengths_arr,
        scenario_ids=np.array(scenario_ids),
        agent_slot_indices=np.array(agent_slot_indices, dtype=np.int32),
        vocab_size=np.array([special["VOCAB_SIZE"]], dtype=np.int32),
        num_clusters=np.array([cfgm.num_clusters], dtype=np.int32),
        token_window=np.array([cfgm.token_window], dtype=np.int32),
        max_agents=np.array([cfgm.max_agents], dtype=np.int32),
        pad_id=np.array([special["PAD"]], dtype=np.int32),
        bos_id=np.array([special["BOS"]], dtype=np.int32),
        eos_id=np.array([special["EOS"]], dtype=np.int32),
        agent_start_id=np.array([special["AGENT_START"]], dtype=np.int32),
        agent_end_id=np.array([special["AGENT_END"]], dtype=np.int32),
    )

    print(f"[build_marginal_lm_dataset] Saved: {out_path}")
    return out_path


def main():
    cfgm = BuildMarginalConfig()
    build_dataset(cfgm)


if __name__ == "__main__":
    main()
        