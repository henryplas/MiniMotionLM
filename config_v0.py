import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "training_20s")
CODEBOOK_PATH = os.path.join(BASE_DIR, "motion_codebook_k256.npz")

# Dataset slice (explicitly list to avoid accidental expansion)
TRAIN_SHARDS = [
    os.path.join(DATA_DIR, f"training_20s.tfrecord-{i:05d}-of-01000")
    for i in range(10)
]

# Agent selection
INCLUDE_EGO = True
USE_TRACKS_TO_PREDICT = True
MAX_AGENTS = 16

# Tokenization
NUM_CLUSTERS = 256
ANGLE_WRAP = True  # if your code uses it

# Sequence
TOKEN_WINDOW = 60  # replace with the value stored in your joint_lm_v0.npz

# Model (match your current joint model)
D_MODEL = 128
N_LAYERS = 4
N_HEADS = 4
DROPOUT = 0.1

# Training
BATCH_SIZE = 16
LR = 3e-4
WEIGHT_DECAY = 0.01
MAX_EPOCHS = 30
NUM_WORKERS = 3
