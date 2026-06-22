import os
from typing import Dict, Any, List, Optional

import numpy as np
import tensorflow as tf

from waymo_open_dataset.protos import scenario_pb2

from motion_preproc import (
    BASE_DIR,
    scenario_to_trajectories,
)

from config_v0 import (
    TRAIN_SHARDS,
    CODEBOOK_PATH,
    NUM_CLUSTERS,
    MAX_AGENTS,
)

# Optional config values (won't crash if not present)
try:
    from config_v0 import INCLUDE_EGO, USE_TRACKS_TO_PREDICT
except ImportError:
    INCLUDE_EGO = True
    USE_TRACKS_TO_PREDICT = True


# ---------------------------------------------------------------------
# 1. Load codebook
# ---------------------------------------------------------------------

def load_codebook(path: str = CODEBOOK_PATH) -> Dict[str, Any]:
    data = np.load(path)
    centers = data["centers"].astype(np.float32)   # [K, 4] normalized space
    mean = data["mean"].astype(np.float32)         # [1, 4]
    std = data["std"].astype(np.float32)           # [1, 4]
    num_clusters = int(data["num_clusters"])
    return {
        "centers": centers,
        "mean": mean,
        "std": std,
        "num_clusters": num_clusters,
        "path": path,
    }


def wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap angle to (-pi, pi], safely handling NaNs/Infs."""
    out = np.array(angle, dtype=np.float32, copy=True)
    mask = np.isfinite(out)
    out[mask] = (out[mask] + np.pi) % (2.0 * np.pi) - np.pi
    return out


# ---------------------------------------------------------------------
# 2. TFRecord helpers (frozen by config)
# ---------------------------------------------------------------------

def list_scenario_files() -> List[str]:
    """
    Use TRAIN_SHARDS from config_v0 to prevent dataset drift.
    """
    files = [p for p in TRAIN_SHARDS if os.path.exists(p)]
    missing = [p for p in TRAIN_SHARDS if not os.path.exists(p)]

    print("[motion_tokens] Using TRAIN_SHARDS from config_v0")
    print(f"[motion_tokens] Found {len(files)} / {len(TRAIN_SHARDS)} shards on disk")

    if missing:
        print("[motion_tokens] WARNING: Missing shards (showing up to 5):")
        for m in missing[:5]:
            print("   ", m)

    return files


def iterate_scenarios_in_shard(
    shard_path: str,
    max_scenarios: Optional[int] = None,
):
    dataset = tf.data.TFRecordDataset(shard_path, compression_type="")
    for i, data in enumerate(dataset):
        if max_scenarios is not None and i >= max_scenarios:
            break
        scn = scenario_pb2.Scenario()
        scn.ParseFromString(data.numpy())
        yield scn


# ---------------------------------------------------------------------
# 3. Scenario -> per-agent motion vectors
# ---------------------------------------------------------------------

def scenario_to_motion_tensor(
    scn: scenario_pb2.Scenario,
    use_tracks_to_predict: bool = USE_TRACKS_TO_PREDICT,
    include_ego: bool = INCLUDE_EGO,
    max_agents: int = MAX_AGENTS,
) -> Dict[str, Any]:
    """
    Returns a dict with:
      motions: [N, T-1, 4] float32  (dx, dy, d_heading, speed_next)
      valid_step: [N, T-1] bool     where both t and t+1 states are valid
      plus meta from scenario_to_trajectories
    """
    traj = scenario_to_trajectories(
        scn,
        use_tracks_to_predict=use_tracks_to_predict,
        include_ego=include_ego,
        max_agents=max_agents,
    )

    xy = traj["xy"]              # [N, T, 2]
    heading = traj["heading"]    # [N, T]
    speed = traj["speed"]        # [N, T]
    valid = traj["valid"]        # [N, T]

    dxdy = np.diff(xy, axis=1)               # [N, T-1, 2]
    d_heading = np.diff(heading, axis=1)     # [N, T-1]
    d_heading = wrap_angle(d_heading)
    speed_next = speed[:, 1:]                # [N, T-1]

    valid_step = valid[:, :-1] & valid[:, 1:]  # [N, T-1]

    motions = np.concatenate(
        [
            dxdy,
            d_heading[..., None],
            speed_next[..., None],
        ],
        axis=-1,
    ).astype(np.float32)  # [N, T-1, 4]

    return {
        "motions": motions,
        "valid_step": valid_step,
        **traj,
    }


# ---------------------------------------------------------------------
# 4. Quantize motions -> tokens
# ---------------------------------------------------------------------

def quantize_motions_to_tokens(
    motions: np.ndarray,          # [N, T-1, 4]
    valid_step: np.ndarray,       # [N, T-1]
    codebook: Dict[str, Any],
) -> np.ndarray:
    """
    Assign each valid motion vector to nearest codebook center.

    Returns:
      tokens: [N, T-1] int32, -1 where invalid
    """
    centers = codebook["centers"]   # [K, 4] normalized space
    mean = codebook["mean"]         # [1, 4]
    std = codebook["std"]           # [1, 4]

    N, L, D = motions.shape
    if D != 4:
        raise ValueError(f"Expected motions last dim 4, got {D}")

    tokens = np.full((N, L), -1, dtype=np.int32)

    flat = motions.reshape(-1, D)
    vflat = valid_step.reshape(-1)

    if not np.any(vflat):
        return tokens

    flat_valid = flat[vflat]
    flat_valid_norm = (flat_valid - mean) / std

    diff = flat_valid_norm[:, None, :] - centers[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    nearest = np.argmin(dist2, axis=1).astype(np.int32)

    tokens_flat = tokens.reshape(-1)
    tokens_flat[vflat] = nearest
    return tokens_flat.reshape(N, L)


def tokenize_scenario(
    scn: scenario_pb2.Scenario,
    codebook: Dict[str, Any],
    use_tracks_to_predict: bool = USE_TRACKS_TO_PREDICT,
    include_ego: bool = INCLUDE_EGO,
    max_agents: int = MAX_AGENTS,
) -> Dict[str, Any]:
    """
    High-level tokenizer for one scenario.

    Returns:
      tokens: [N, T-1] int32
      valid_step: [N, T-1] bool
      motions: [N, T-1, 4] float32
      plus meta
    """
    packed = scenario_to_motion_tensor(
        scn,
        use_tracks_to_predict=use_tracks_to_predict,
        include_ego=include_ego,
        max_agents=max_agents,
    )

    motions = packed["motions"]
    valid_step = packed["valid_step"]
    tokens = quantize_motions_to_tokens(motions, valid_step, codebook)

    # Keep meta keys that your downstream scripts expect.
    meta_keys = [
        "scenario_id",
        "timestamps",
        "agent_track_indices",
        "agent_types",
        "current_time_index",
    ]

    meta = {k: packed[k] for k in meta_keys if k in packed}

    return {
        "tokens": tokens,
        "valid_step": valid_step,
        "motions": motions,
        **meta,
    }


# ---------------------------------------------------------------------
# 5. Demo
# ---------------------------------------------------------------------

def main():
    codebook = load_codebook(CODEBOOK_PATH)
    print(f"[motion_tokens] Loaded codebook: {codebook['path']} (K={codebook['num_clusters']})")

    files = list_scenario_files()
    if not files:
        print("[motion_tokens] No TFRecord shards found.")
        return

    shard = files[0]
    scn = next(iterate_scenarios_in_shard(shard, max_scenarios=1))

    out = tokenize_scenario(scn, codebook)

    tokens = out["tokens"]
    valid_step = out["valid_step"]

    print(f"\nScenario id        : {out.get('scenario_id', '<unknown>')}")
    print(f"tokens shape       : {tokens.shape}    # [N, T-1]")
    print(f"valid_step shape   : {valid_step.shape}")
    print(f"num valid tokens   : {int(valid_step.sum())}")

    if valid_step.any():
        used = tokens[valid_step].tolist()
        print(f"unique tokens used : {len(set(used))}")
    else:
        print("unique tokens used : 0")

    if tokens.shape[0] > 0:
        print("\nAgent 0 first 30 tokens (invalid = -1):")
        print(tokens[0, :30].tolist())


if __name__ == "__main__":
    main()
