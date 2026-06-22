# train_marginal_lm_v0.py
#
# Wrapper around train_joint_lm_v0.py to train the marginal baseline
# with the exact same architecture/training loop.
#
# Usage:
#   cd ~/waymo
#   python train_marginal_lm_v0.py
#
# Optional overrides:
#   python train_marginal_lm_v0.py --max_epochs 10 --batch_size 8

import sys

try:
    import config_v0 as cfg
except Exception:
    cfg = None

def _cfg_get(name: str, default):
    return getattr(cfg, name, default) if cfg is not None else default


def main():
    # Import the joint trainer's main
    from train_joint_lm_v0 import main as joint_train_main

    # Inject default args if user didn't pass them
    argv = sys.argv[1:]

    if "--data" not in argv:
        argv = ["--data", _cfg_get("MARGINAL_DATASET", "marginal_lm_v0.npz")] + argv

    if "--max_epochs" not in argv:
        argv = ["--max_epochs", str(_cfg_get("MAX_EPOCHS", 10))] + argv

    if "--batch_size" not in argv:
        argv = ["--batch_size", str(_cfg_get("BATCH_SIZE", 8))] + argv

    # Rebuild sys.argv to mimic CLI usage
    sys.argv = [sys.argv[0]] + argv

    joint_train_main()


if __name__ == "__main__":
    main()
