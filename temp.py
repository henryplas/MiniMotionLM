import os
import glob
import tensorflow as tf
import matplotlib.pyplot as plt

from waymo_open_dataset.protos import scenario_pb2


# --------------------------------------------------------------------------------------
# 1. Point DATA_DIR to the folder that contains your TFRecord files
# --------------------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "training_20s")

print("DATA_DIR:", DATA_DIR)


def list_scenario_files(data_dir=DATA_DIR, pattern="training_20s.tfrecord-*"):
    files = sorted(glob.glob(os.path.join(data_dir, pattern)))
    print(f"Found {len(files)} TFRecord shards")
    for f in files[:10]:
        print("  ", os.path.basename(f))
    return files


# --------------------------------------------------------------------------------------
# 2. TFRecord -> Scenario proto
# --------------------------------------------------------------------------------------

def load_scenario(filename, index=0):
    """
    Load one Scenario proto from a TFRecord shard.
    """
    print(f"Loading scenario {index} from file: {filename}")
    dataset = tf.data.TFRecordDataset(filename, compression_type="")
    for i, data in enumerate(dataset):
        if i == index:
            scenario = scenario_pb2.Scenario()
            scenario.ParseFromString(data.numpy())
            return scenario
    raise IndexError(f"File {filename} has fewer than {index + 1} scenarios")


# --------------------------------------------------------------------------------------
# 3. Basic textual summary of a Scenario
# --------------------------------------------------------------------------------------

def summarize_scenario(scn: scenario_pb2.Scenario):
    num_timestamps = len(scn.timestamps_seconds)
    num_tracks = len(scn.tracks)
    num_map_features = len(scn.map_features)
    ego_idx = scn.sdc_track_index
    current_idx = scn.current_time_index

    print("\n=== Scenario summary ===")
    print(f"scenario_id         : {scn.scenario_id}")
    print(f"#timestamps         : {num_timestamps}")
    print(f"#tracks (agents)    : {num_tracks}")
    print(f"#map_features       : {num_map_features}")
    print(f"ego track index     : {ego_idx}")
    print(f"current_time_index  : {current_idx}")

    type_counts = {}
    for tr in scn.tracks:
        t = tr.object_type
        type_counts[t] = type_counts.get(t, 0) + 1

    obj_type_name = scenario_pb2.Track.ObjectType.Name

    print("\nTrack types:")
    for t, count in sorted(type_counts.items()):
        print(f"  {obj_type_name(t):<15} : {count}")

    print("\ntracks_to_predict indices (first 20):", list(scn.tracks_to_predict)[:20])
    print("==========================\n")


# --------------------------------------------------------------------------------------
# 4. Helpers for plotting trajectories (bird's-eye view)
# --------------------------------------------------------------------------------------

def get_track_xy_over_time(scn: scenario_pb2.Scenario, track, only_valid=True):
    xs, ys, ts = [], [], []
    for t_idx, state in enumerate(track.states):
        if only_valid and not state.valid:
            continue
        xs.append(state.center_x)
        ys.append(state.center_y)
        ts.append(t_idx)
    return xs, ys, ts


def plot_scenario_with_targets(
    scn: scenario_pb2.Scenario,
    max_tracks: int = 80,
    figsize=(8, 8),
    save_path: str = None,
):
    current_idx = scn.current_time_index
    ego_idx = scn.sdc_track_index
    targets = set(scn.tracks_to_predict)

    fig, ax = plt.subplots(figsize=figsize)

    for i, track in enumerate(scn.tracks):
        if i >= max_tracks:
            break

        xs, ys, ts = get_track_xy_over_time(scn, track)
        if not xs:
            continue

        hist_x, hist_y, fut_x, fut_y = [], [], [], []
        for x, y, t_idx in zip(xs, ys, ts):
            if t_idx <= current_idx:
                hist_x.append(x)
                hist_y.append(y)
            else:
                fut_x.append(x)
                fut_y.append(y)

        if i == ego_idx:
            lw = 3.0
        elif i in targets:
            lw = 2.0
        else:
            lw = 0.8

        if len(hist_x) > 1:
            ax.plot(hist_x, hist_y, linestyle="-", linewidth=lw)
        if len(fut_x) > 1:
            ax.plot(fut_x, fut_y, linestyle="--", linewidth=lw)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("center_x (m)")
    ax.set_ylabel("center_y (m)")
    ax.grid(True)
    ax.set_title(
        f"Scenario {scn.scenario_id}\n"
        f"ego bold, tracks_to_predict medium, others thin"
    )

    plt.tight_layout()

    if save_path is not None:
        print(f"Saving plot to: {save_path}")
        fig.savefig(save_path, dpi=150)
    else:
        plt.show()

    plt.close(fig)


# --------------------------------------------------------------------------------------
# 5. Main: list files, load one scenario, summarize, plot
# --------------------------------------------------------------------------------------

def main():
    print("Listing scenario files...")
    files = list_scenario_files()
    if not files:
        print("No TFRecord shards found. Check DATA_DIR and filenames.")
        return

    example_file = files[0]
    print("\nUsing file:", example_file)

    try:
        scenario = load_scenario(example_file, index=0)
    except Exception:
        import traceback
        print("Error while loading scenario:")
        traceback.print_exc()
        return

    print("Scenario loaded.")
    summarize_scenario(scenario)

    print("Plotting...")
    out_path = os.path.join(BASE_DIR, "scenario_00000.png")
    plot_scenario_with_targets(scenario, save_path=out_path)
    print("Done.")


if __name__ == "__main__":
    main()
