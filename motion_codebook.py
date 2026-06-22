import os
from typing import Dict, Any, List, Optional

import numpy as np
import tensorflow as tf
from sklearn.cluster import MiniBatchKMeans

from waymo_open_dataset.protos import scenario_pb2
from motion_preproc import scenario_to_trajectories

from config_v0 import (
    TRAIN_SHARDS,
    CODEBOOK_PATH,
    NUM_CLUSTERS,
    MAX_AGENTS,
)

# Optional config values (won't crash if not present in your config_v0.py)
try:
    from config_v0 import INCLUDE_EGO, USE_TRACKS_TO_PREDICT
except ImportError:
    INCLUDE_EGO = True
    USE_TRACKS_TO_PREDICT = True


# --------------------------------------------------------------------------------------
# 1. Enumerate scenarios in TFRecord shards (frozen by config)
# --------------------------------------------------------------------------------------

def list_scenario_files() -> List[str]:
    """
    Return the shard list from config_v0 to prevent accidental dataset drift.
    """
    files = [p for p in TRAIN_SHARDS if os.path.exists(p)]
    missing = [p for p in TRAIN_SHARDS if not os.path.exists(p)]

    print(f"[motion_codebook] Using TRAIN_SHARDS from config_v0")
    print(f"[motion_codebook] Found {len(files)} / {len(TRAIN_SHARDS)} shards on disk")

    if files:
        for f in files[:10]:
            print("   ", os.path.basename(f))

    if missing:
        print("[motion_codebook] WARNING: Missing shards (showing up to 5):")
        for m in missing[:5]:
            print("   ", m)

    return files


def iterate_scenarios_in_shard(
    shard_path: str,
    max_scenarios: Optional[int] = None,
):
    """
    Yield Scenario protos from a TFRecord shard.

    Args:
        max_scenarios: optional cap on how many scenarios to read from this shard.
    """
    dataset = tf.data.TFRecordDataset(shard_path, compression_type="")
    for i, data in enumerate(dataset):
        if max_scenarios is not None and i >= max_scenarios:
            break
        scn = scenario_pb2.Scenario()
        scn.ParseFromString(data.numpy())
        yield scn


# --------------------------------------------------------------------------------------
# 2. Scenario -> motion vectors [dx, dy, d_heading, speed]
# --------------------------------------------------------------------------------------

def wrap_angle(angle: np.ndarray) -> np.ndarray:
    """
    Wrap angle to (-pi, pi], safely handling NaNs/Infs.
    This avoids the 'invalid value encountered in remainder' warning.
    """
    out = np.array(angle, dtype=np.float32, copy=True)
    mask = np.isfinite(out)
    out[mask] = (out[mask] + np.pi) % (2.0 * np.pi) - np.pi
    return out


def scenario_to_motion_vectors(
    scn: scenario_pb2.Scenario,
    use_tracks_to_predict: bool = USE_TRACKS_TO_PREDICT,
    include_ego: bool = INCLUDE_EGO,
    max_agents: int = MAX_AGENTS,
) -> np.ndarray:
    """
    Convert a Scenario into per-step motion vectors.

    Returns:
        motions: [M, 4] float32, where each row is
                 [dx, dy, d_heading, speed_next]
        Only steps where both t and t+1 are valid for that agent are used.
    """
    traj = scenario_to_trajectories(
        scn,
        use_tracks_to_predict=use_tracks_to_predict,
        include_ego=include_ego,
        max_agents=max_agents,
    )

    xy = traj["xy"]            # [N, T, 2]
    heading = traj["heading"]  # [N, T]
    speed = traj["speed"]      # [N, T]
    valid = traj["valid"]      # [N, T]

    # Compute deltas along time axis
    dxdy = np.diff(xy, axis=1)            # [N, T-1, 2]
    d_heading = np.diff(heading, axis=1)  # [N, T-1]
    d_heading = wrap_angle(d_heading)
    speed_next = speed[:, 1:]             # [N, T-1]

    # Only keep steps where both t and t+1 are valid
    valid_step = valid[:, :-1] & valid[:, 1:]  # [N, T-1]

    # Flatten N, T-1
    dxdy_flat = dxdy.reshape(-1, 2)
    d_heading_flat = d_heading.reshape(-1)
    speed_flat = speed_next.reshape(-1)
    valid_flat = valid_step.reshape(-1)

    # Keep only valid steps
    mask = valid_flat
    dxdy_flat = dxdy_flat[mask]
    d_heading_flat = d_heading_flat[mask]
    speed_flat = speed_flat[mask]

    if dxdy_flat.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32)

    motions = np.stack(
        [
            dxdy_flat[:, 0],
            dxdy_flat[:, 1],
            d_heading_flat,
            speed_flat,
        ],
        axis=-1,
    ).astype(np.float32)

    return motions  # [M, 4]


# --------------------------------------------------------------------------------------
# 3. Collect motion vectors from many scenarios
# --------------------------------------------------------------------------------------

def collect_motion_vectors(
    max_scenarios_per_shard: int = 64,
    max_total_motions: int = 200_000,
) -> np.ndarray:
    """
    Sample motion vectors from multiple shards / scenarios.

    Args:
        max_scenarios_per_shard: cap on scenarios per shard.
        max_total_motions: maximum number of motion vectors to keep.

    Returns:
        motions: [M, 4] float32, M <= max_total_motions
    """
    files = list_scenario_files()
    all_motions: List[np.ndarray] = []
    total = 0

    if not files:
        print("[motion_codebook] No shards available; aborting collection.")
        return np.zeros((0, 4), dtype=np.float32)

    for shard_idx, shard_path in enumerate(files):
        print(f"[motion_codebook] Reading shard {shard_idx}: {shard_path}")

        for scn in iterate_scenarios_in_shard(
            shard_path, max_scenarios=max_scenarios_per_shard
        ):
            motions = scenario_to_motion_vectors(scn)
            if motions.size == 0:
                continue

            all_motions.append(motions)
            total += motions.shape[0]

            if total >= max_total_motions:
                print(f"[motion_codebook] Reached max_total_motions={max_total_motions}")
                motions_concat = np.concatenate(all_motions, axis=0)
                return motions_concat[:max_total_motions]

    if not all_motions:
        print("[motion_codebook] No motion vectors collected.")
        return np.zeros((0, 4), dtype=np.float32)

    motions_concat = np.concatenate(all_motions, axis=0)
    if motions_concat.shape[0] > max_total_motions:
        motions_concat = motions_concat[:max_total_motions]

    return motions_concat


# --------------------------------------------------------------------------------------
# 4. Fit k-means codebook and save
# --------------------------------------------------------------------------------------

def fit_motion_codebook(
    motions: np.ndarray,
    num_clusters: int = NUM_CLUSTERS,
    batch_size: int = 2048,
    max_iter: int = 200,
) -> Dict[str, Any]:
    """
    Fit a MiniBatchKMeans codebook on motion vectors.

    Args:
        motions: [M, 4] float32
    Returns:
        dict with 'centers', 'mean', 'std', 'num_clusters'
    """
    if motions.ndim != 2 or motions.shape[1] != 4:
        raise ValueError(f"Expected motions [M,4], got {motions.shape}")

    print(f"[motion_codebook] Fitting MiniBatchKMeans with {motions.shape[0]} samples")
    print(f"[motion_codebook] num_clusters={num_clusters}, batch_size={batch_size}, max_iter={max_iter}")

    # Normalize features (per dimension) before clustering
    mean = motions.mean(axis=0, keepdims=True)
    std = motions.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0  # avoid division by tiny numbers

    motions_norm = (motions - mean) / std

    kmeans = MiniBatchKMeans(
        n_clusters=num_clusters,
        batch_size=batch_size,
        max_iter=max_iter,
        verbose=1,
        random_state=0,
        n_init=10,  # explicit for compatibility + no warning
        reassignment_ratio=0.01,
    )

    kmeans.fit(motions_norm)

    centers = kmeans.cluster_centers_.astype(np.float32)  # normalized space

    codebook = {
        "centers": centers,
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "num_clusters": int(num_clusters),
    }
    return codebook


def save_codebook(codebook: Dict[str, Any], path: str = CODEBOOK_PATH) -> str:
    """
    Save codebook dict as an .npz file.

    The path defaults to CODEBOOK_PATH from config_v0 to keep v0 stable.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    np.savez(
        path,
        centers=codebook["centers"],
        mean=codebook["mean"],
        std=codebook["std"],
        num_clusters=codebook["num_clusters"],
    )
    print(f"[motion_codebook] Saved codebook to {path}")
    return path


# --------------------------------------------------------------------------------------
# 5. CLI entrypoint
# --------------------------------------------------------------------------------------

def main():
    # 1) Collect motion vectors from frozen v0 shards
    motions = collect_motion_vectors(
        max_scenarios_per_shard=64,
        max_total_motions=200_000,
    )

    if motions.shape[0] == 0:
        print("[motion_codebook] No motions collected; aborting.")
        return

    print(f"[motion_codebook] Collected motions shape: {motions.shape}")  # [M, 4]

    # 2) Fit k-means codebook using config_v0 NUM_CLUSTERS
    codebook = fit_motion_codebook(
        motions,
        num_clusters=NUM_CLUSTERS,
        batch_size=2048,
        max_iter=200,
    )

    # 3) Save to disk at the config path
    save_codebook(codebook, CODEBOOK_PATH)


if __name__ == "__main__":
    main()
