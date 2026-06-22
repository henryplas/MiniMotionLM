import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import tensorflow as tf

from waymo_open_dataset.protos import scenario_pb2

from motion_tokens import (
    load_codebook,
    tokenize_scenario,
)

from config_v0 import (
    BASE_DIR,
    TRAIN_SHARDS,
    CODEBOOK_PATH,
    NUM_CLUSTERS,
    MAX_AGENTS,
    TOKEN_WINDOW,
)

# Optional config values
try:
    from config_v0 import INCLUDE_EGO, USE_TRACKS_TO_PREDICT
except ImportError:
    INCLUDE_EGO = True
    USE_TRACKS_TO_PREDICT = True


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------

@dataclass
class BuildConfig:
    max_scenarios_per_shard: int = 64
    max_total_scenarios: int = 300  # keep small for v0

    num_clusters: int = NUM_CLUSTERS
    max_agents: int = MAX_AGENTS
    token_window: int = TOKEN_WINDOW

    out_name: str = "joint_lm_v0.npz"


# --------------------------------------------------------------------------------------
# TFRecord helpers (frozen by config)
# --------------------------------------------------------------------------------------

def list_scenario_files() -> List[str]:
    files = [p for p in TRAIN_SHARDS if os.path.exists(p)]
    missing = [p for p in TRAIN_SHARDS if not os.path.exists(p)]

    print("[build_joint_lm_dataset] Using TRAIN_SHARDS from config_v0")
    print(f"[build_joint_lm_dataset] Found {len(files)} / {len(TRAIN_SHARDS)} shards on disk")

    if missing:
        print("[build_joint_lm_dataset] WARNING: Missing shards (showing up to 5):")
        for m in missing[:5]:
            print("   ", m)

    return files


def iterate_scenarios_in_shard(shard_path: str, max_scenarios: Optional[int] = None):
    dataset = tf.data.TFRecordDataset(shard_path, compression_type="")
    for i, data in enumerate(dataset):
        if max_scenarios is not None and i >= max_scenarios:
            break
        scn = scenario_pb2.Scenario()
        scn.ParseFromString(data.numpy())
        yield scn


# --------------------------------------------------------------------------------------
# Sequence format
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


def build_joint_sequence(
    tokens_2d: np.ndarray,      # [N, L] int32, -1 invalid
    valid_2d: np.ndarray,       # [N, L] bool
    special: Dict[str, int],
    token_window: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sequence:
      BOS
      for agent in 0..N-1:
         AGENT_START
         tokens[a, :token_window] with invalid -> PAD
         AGENT_END
      EOS
    """
    N, L = tokens_2d.shape
    W = min(token_window, L)

    seq: List[int] = [special["BOS"]]
    loss_mask: List[bool] = [False]

    for a in range(N):
        seq.append(special["AGENT_START"])
        loss_mask.append(False)

        for t in range(W):
            if valid_2d[a, t] and tokens_2d[a, t] >= 0:
                seq.append(int(tokens_2d[a, t]))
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

def build_dataset(cfg: BuildConfig) -> str:
    if not os.path.exists(CODEBOOK_PATH):
        raise FileNotFoundError(
            f"Missing codebook: {CODEBOOK_PATH}. "
            f"Run motion_codebook.py first."
        )

    codebook = load_codebook(CODEBOOK_PATH)
    if codebook["num_clusters"] != cfg.num_clusters:
        raise ValueError(
            f"Codebook K={codebook['num_clusters']} does not match cfg.num_clusters={cfg.num_clusters}"
        )

    special = make_special_ids(cfg.num_clusters)
    files = list_scenario_files()
    if not files:
        raise RuntimeError("No TFRecord shards found.")

    sequences = []
    masks = []
    scenario_ids = []

    total_scenarios = 0

    for shard_i, shard in enumerate(files):
        print(f"[build_joint_lm_dataset] Reading shard {shard_i}: {shard}")

        for scn in iterate_scenarios_in_shard(shard, max_scenarios=cfg.max_scenarios_per_shard):
            out = tokenize_scenario(
                scn,
                codebook=codebook,
                use_tracks_to_predict=USE_TRACKS_TO_PREDICT,
                include_ego=INCLUDE_EGO,
                max_agents=cfg.max_agents,
            )

            tokens = out["tokens"]           # [N, L]
            valid_step = out["valid_step"]   # [N, L]

            seq, loss_mask = build_joint_sequence(
                tokens_2d=tokens,
                valid_2d=valid_step,
                special=special,
                token_window=cfg.token_window,
            )

            sequences.append(seq)
            masks.append(loss_mask)
            scenario_ids.append(out.get("scenario_id", ""))

            total_scenarios += 1
            if total_scenarios >= cfg.max_total_scenarios:
                break

        if total_scenarios >= cfg.max_total_scenarios:
            break

    if total_scenarios == 0:
        raise RuntimeError("No scenarios tokenized.")

    max_len = max(s.shape[0] for s in sequences)
    print(f"[build_joint_lm_dataset] Built {total_scenarios} sequences; max_len={max_len}")

    pad_id = special["PAD"]

    input_ids = np.full((total_scenarios, max_len), pad_id, dtype=np.int32)
    loss_masks = np.zeros((total_scenarios, max_len), dtype=bool)
    lengths = np.zeros((total_scenarios,), dtype=np.int32)

    for i, (seq, mask) in enumerate(zip(sequences, masks)):
        Ls = seq.shape[0]
        input_ids[i, :Ls] = seq
        loss_masks[i, :Ls] = mask
        lengths[i] = Ls

    out_path = os.path.join(BASE_DIR, cfg.out_name)
    np.savez(
        out_path,
        input_ids=input_ids,
        loss_mask=loss_masks,
        lengths=lengths,
        scenario_ids=np.array(scenario_ids),

        vocab_size=np.array([special["VOCAB_SIZE"]], dtype=np.int32),
        num_clusters=np.array([cfg.num_clusters], dtype=np.int32),
        token_window=np.array([cfg.token_window], dtype=np.int32),
        max_agents=np.array([cfg.max_agents], dtype=np.int32),

        pad_id=np.array([special["PAD"]], dtype=np.int32),
        bos_id=np.array([special["BOS"]], dtype=np.int32),
        eos_id=np.array([special["EOS"]], dtype=np.int32),
        agent_start_id=np.array([special["AGENT_START"]], dtype=np.int32),
        agent_end_id=np.array([special["AGENT_END"]], dtype=np.int32),
    )

    print(f"[build_joint_lm_dataset] Saved: {out_path}")
    return out_path


def main():
    cfg = BuildConfig()
    build_dataset(cfg)


if __name__ == "__main__":
    main()
