# inspect_joint_vs_marginal.py
#
# Inspect all checkpoints in checkpoints_joint_lm_v0 and label them
# as JOINT or MARGINAL by matching max_seq_len to the NPZ datasets.

import os
import glob
import numpy as np
import torch  # needed because Lightning uses it under the hood

from train_joint_lm_v0 import MotionLMModule


def load_seq_len(npz_path: str) -> int:
    arr = np.load(npz_path, allow_pickle=True)
    return arr["input_ids"].shape[1]


def main():
    base_dir = os.getcwd()

    joint_path = os.path.join(base_dir, "joint_lm_v0.npz")
    marg_path  = os.path.join(base_dir, "marginal_lm_v0.npz")

    joint_len = load_seq_len(joint_path) if os.path.exists(joint_path) else None
    marg_len  = load_seq_len(marg_path) if os.path.exists(marg_path) else None

    print("=== Dataset sequence lengths ===")
    print(f"joint_lm_v0.npz    : seq_len={joint_len}")
    print(f"marginal_lm_v0.npz : seq_len={marg_len}")
    print()

    ckpt_dir = os.path.join(base_dir, "checkpoints_joint_lm_v0")
    ckpts = sorted(glob.glob(os.path.join(ckpt_dir, "*.ckpt")))
    if not ckpts:
        print(f"No checkpoints found in {ckpt_dir}")
        return

    print("=== Checkpoints ===")
    for ckpt in ckpts:
        try:
            module = MotionLMModule.load_from_checkpoint(ckpt, map_location="cpu")
            max_seq_len = int(module.hparams.max_seq_len)
        except Exception as e:
            print(f"{os.path.basename(ckpt)} -> ERROR loading: {e}")
            continue

        if joint_len is not None and max_seq_len == joint_len:
            kind = "JOINT"
        elif marg_len is not None and max_seq_len == marg_len:
            kind = "MARGINAL"
        else:
            kind = "UNKNOWN"

        print(
            f"{os.path.basename(ckpt)} -> max_seq_len={max_seq_len} "
            f"-> {kind}"
        )


if __name__ == "__main__":
    main()
