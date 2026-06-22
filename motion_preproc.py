import os
import glob
from typing import Dict, Any, List

import numpy as np
import tensorflow as tf
from waymo_open_dataset.protos import scenario_pb2


# --------------------------------------------------------------------------------------
# 1. File listing / Scenario loading (same style as temp.py)
# --------------------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "training_20s")


def list_scenario_files(
    data_dir: str = DATA_DIR,
    pattern: str = "training_20s.tfrecord-*",
) -> List[str]:
    """Return sorted list of TFRecord shard paths."""
    files = sorted(glob.glob(os.path.join(data_dir, pattern)))
    print(f"[motion_preproc] Found {len(files)} TFRecord shards in {data_dir}")
    return files


def load_scenario(filename: str, index: int = 0) -> scenario_pb2.Scenario:
    """Load a single Scenario proto from a TFRecord shard."""
    dataset = tf.data.TFRecordDataset(filename, compression_type="")
    for i, data in enumerate(dataset):
        if i == index:
            scn = scenario_pb2.Scenario()
            scn.ParseFromString(data.numpy())
            return scn
    raise IndexError(f"File {filename} has fewer than {index + 1} scenarios")


# --------------------------------------------------------------------------------------
# 2. Scenario -> dense per-agent trajectories
# --------------------------------------------------------------------------------------

def _choose_agent_indices(
    scn: scenario_pb2.Scenario,
    use_tracks_to_predict: bool = True,
    include_ego: bool = True,
    max_agents: int = 32,
) -> List[int]:
    """
    Decide which track indices to keep for modeling.

    - Optionally prefer tracks_to_predict (those you are evaluated on).
    - Optionally ensure the SDC (ego) is included and placed first.
    - Limit to max_agents for tractability.
    """
    all_tracks = list(range(len(scn.tracks)))

    if use_tracks_to_predict and len(scn.tracks_to_predict) > 0:
        idxs = list(scn.tracks_to_predict)
    else:
        idxs = all_tracks

    # Ensure uniqueness while preserving order
    seen = set()
    idxs_unique = []
    for i in idxs:
        if i not in seen:
            seen.add(i)
            idxs_unique.append(i)

    # Optionally add ego track and put it first
    ego_idx = scn.sdc_track_index
    if include_ego and ego_idx >= 0:
        if ego_idx in idxs_unique:
            idxs_unique.remove(ego_idx)
        idxs_unique.insert(0, ego_idx)

    # Fallback: if list is empty (no tracks_to_predict and ego disabled),
    # keep all tracks.
    if not idxs_unique:
        idxs_unique = all_tracks

    # Truncate to max_agents
    return idxs_unique[:max_agents]


def scenario_to_trajectories(
    scn: scenario_pb2.Scenario,
    use_tracks_to_predict: bool = True,
    include_ego: bool = True,
    max_agents: int = 32,
) -> Dict[str, Any]:
    """
    Convert a Scenario into dense per-agent trajectories.

    Returns a dict with:
      - 'timestamps': [T] float32 (seconds)
      - 'agent_track_indices': [N] int32 (indices into scn.tracks)
      - 'agent_types': [N] int32 (enum values for object type)
      - 'xy': [N, T, 2] float32 (center_x, center_y; NaN where invalid)
      - 'heading': [N, T] float32 (radians; NaN where invalid)
      - 'speed': [N, T] float32 (m/s; NaN where invalid)
      - 'valid': [N, T] bool (True where agent state is valid)
      - 'current_time_index': int
    """
    T = len(scn.timestamps_seconds)
    agent_indices = _choose_agent_indices(
        scn,
        use_tracks_to_predict=use_tracks_to_predict,
        include_ego=include_ego,
        max_agents=max_agents,
    )
    N = len(agent_indices)

    timestamps = np.array(scn.timestamps_seconds, dtype=np.float32)  # [T]

    xy = np.full((N, T, 2), np.nan, dtype=np.float32)
    heading = np.full((N, T), np.nan, dtype=np.float32)
    speed = np.full((N, T), np.nan, dtype=np.float32)
    valid = np.zeros((N, T), dtype=bool)
    agent_types = np.zeros((N,), dtype=np.int32)

    for a_i, track_idx in enumerate(agent_indices):
        track = scn.tracks[track_idx]
        agent_types[a_i] = track.object_type

        for t_idx, state in enumerate(track.states):
            if t_idx >= T:
                break

            if not state.valid:
                continue

            xy[a_i, t_idx, 0] = state.center_x
            xy[a_i, t_idx, 1] = state.center_y
            heading[a_i, t_idx] = state.heading

            vx = state.velocity_x
            vy = state.velocity_y
            speed[a_i, t_idx] = np.sqrt(vx * vx + vy * vy)

            valid[a_i, t_idx] = True

    return {
        "timestamps": timestamps,
        "agent_track_indices": np.array(agent_indices, dtype=np.int32),
        "agent_types": agent_types,
        "xy": xy,
        "heading": heading,
        "speed": speed,
        "valid": valid,
        "current_time_index": int(scn.current_time_index),
        "scenario_id": scn.scenario_id,
    }


# --------------------------------------------------------------------------------------
# 3. Small CLI demo: inspect shapes for the first scenario
# --------------------------------------------------------------------------------------

def demo_inspect_first_scenario():
    files = list_scenario_files()
    if not files:
        print("[motion_preproc] No TFRecord files found.")
        return

    fname = files[0]
    print("[motion_preproc] Using file:", fname)
    scn = load_scenario(fname, index=0)
    traj = scenario_to_trajectories(scn)

    print(f"\nScenario id           : {traj['scenario_id']}")
    print(f"timestamps shape      : {traj['timestamps'].shape}")
    print(f"xy shape              : {traj['xy'].shape}        # [N, T, 2]")
    print(f"heading shape         : {traj['heading'].shape}   # [N, T]")
    print(f"speed shape           : {traj['speed'].shape}     # [N, T]")
    print(f"valid mask shape      : {traj['valid'].shape}     # [N, T]")
    print(f"agent_track_indices   : {traj['agent_track_indices']}")
    print(f"agent_types           : {traj['agent_types']}")
    print(f"current_time_index    : {traj['current_time_index']}")


if __name__ == "__main__":
    demo_inspect_first_scenario()
