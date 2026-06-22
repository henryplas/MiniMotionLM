# MiniMotionLM

A compact, from-scratch **motion language model** for multi-agent trajectory prediction on the Waymo Open Motion Dataset (WOMD). It discretizes agent motion into a learned vocabulary and trains a small GPT-style Transformer to predict trajectories as sequences of tokens — the "motion as language" idea, reimplemented at small scale for fast, legible experimentation.

The repo is built around one core question: how much does modeling agents **jointly** (all agents in a scene, in one sequence) help over modeling them **marginally** (one agent at a time)? Both settings reuse the exact same model and training loop, so the comparison is clean.

## Overview

Rather than regressing continuous `(x, y)` positions, MiniMotionLM:

1. Converts each agent's trajectory into per-step **motion vectors** `[dx, dy, Δheading, speed]`.
2. Quantizes those vectors against a **k-means codebook** (256 entries), turning motion into discrete tokens.
3. Trains a **decoder-only Transformer** with a next-token objective over those tokens.
4. Generates futures by **autoregressive rollout**, decoding tokens back into positions.

It's deliberately a `v0` prototype: small data caps, a single shard slice, and CPU/GPU-friendly model sizes, so the whole pipeline runs end to end without a cluster.

## Approach

### Motion tokenization

`motion_preproc.py` turns a WOMD `Scenario` proto into dense per-agent trajectories (`xy`, `heading`, `speed`, `valid` masks), selecting up to `MAX_AGENTS` agents per scene — the ego vehicle first, then the dataset's `tracks_to_predict`.

`motion_codebook.py` samples motion vectors `[dx, dy, Δheading, speed_next]` across scenarios (only steps where consecutive frames are both valid), normalizes them per-dimension, and fits a `MiniBatchKMeans` codebook with `K = 256` clusters. The codebook (cluster centers plus the normalization mean/std) is saved to `motion_codebook_k256.npz`.

`motion_tokens.py` then assigns each valid motion vector to its nearest codebook center, producing an integer token sequence per agent (invalid steps marked `-1`).

### Model

`train_joint_lm_v0.py` defines `MiniMotionLM`, a standard decoder-only Transformer:

- Token embedding (with a padding index) + learned absolute positional embedding.
- Pre-LayerNorm decoder blocks: causal multi-head self-attention, then a GELU MLP with 4× expansion, each with residual connections.
- Final LayerNorm and a linear projection to vocabulary logits.

Training is a `pytorch_lightning` loop: next-token cross-entropy computed **only on real motion-token positions** (special tokens and padding are masked out), optimized with AdamW (`betas = (0.9, 0.95)`), gradient clipping, and mixed precision. Checkpoints are written to `checkpoints_joint_lm_v0/` (top-2 by training loss). The maximum sequence length is inferred from the dataset.

The vocabulary is `K + 5`: the 256 motion tokens plus `BOS`, `EOS`, `PAD`, `AGENT_START`, and `AGENT_END`.

### Marginal vs. joint

The two settings differ only in how token sequences are assembled:

- **Marginal** (`build_marginal_lm_dataset.py` → `marginal_lm_v0.npz`): each training example is a single agent — `BOS, AGENT_START, <agent tokens>, AGENT_END, EOS`. One scene yields many examples (one per qualifying agent). The model never sees other agents, so it learns each agent's motion in isolation.
- **Joint** (`build_joint_lm_dataset.py` → `joint_lm_v0.npz`): each training example is a whole scene — `BOS, [AGENT_START, <agent tokens>, AGENT_END] × N, EOS`. Because all agents share one sequence, self-attention can relate them, letting the model capture interactions (yielding, following, merging).

`train_marginal_lm_v0.py` is a thin wrapper that runs the joint trainer against the marginal dataset, so the architecture and optimization are identical across both — the only variable is the data layout.

## Evaluation

Two complementary protocols, for both the marginal and joint models:

- **Teacher-forced** (`eval_marginal_lm_v0.py`, `eval_joint_lm_v0.py`): ground-truth context is fed at every step; reports token-level accuracy, average NLL, and perplexity. This measures raw next-token modeling quality.
- **Autoregressive rollout** (`eval_marginal_rollout_v0.py`, `eval_joint_rollout_v0.py`): the first `--prefix_motion_len` motion tokens are used as a prefix, then the model generates the remaining horizon greedily. Generated and ground-truth tokens are decoded to 2D positions (cumulative sum of `dx, dy` from the codebook) and scored with **ADE** and **FDE** in meters. This exposes the open-loop → closed-loop gap, where small per-step errors compound.

`inspect_joint_vs_marginal.py` is a small utility that labels checkpoints as `JOINT` or `MARGINAL` by matching each checkpoint's sequence length to the two datasets — useful because both trainers share one checkpoint directory.

### Results

The teacher-forced decode tracks ground truth closely. In the example scenario below, predicted trajectories (e.g. `Pred A1`, `Pred A3`, `Pred A4`) sit almost directly on top of the ground-truth tracks:

![Teacher-forced decode vs ground truth](eval_teacher_forced_41600af30ab8cc55.png)

Headline rollout metrics (ADE / FDE) and teacher-forced accuracy/perplexity are produced by the eval scripts above. _Add your measured numbers here once finalized._

## Repository structure

```
config_v0.py                  # all hyperparameters + the explicit list of data shards
sanity_v0_config.py           # prints config values and checks shards are found
temp.py                       # scratch: load, summarize, and plot a single scenario

motion_preproc.py             # Scenario proto -> dense per-agent trajectories
motion_codebook.py            # fit a MiniBatchKMeans motion codebook (K=256)
motion_codebook_k256.npz      # saved codebook: centers + normalization mean/std
motion_tokens.py              # quantize motion vectors -> discrete tokens

build_marginal_lm_dataset.py  # one agent per example   -> marginal_lm_v0.npz
build_joint_lm_dataset.py     # all agents per scene     -> joint_lm_v0.npz
marginal_lm_v0.npz            # tokenized marginal dataset
joint_lm_v0.npz               # tokenized joint dataset

train_joint_lm_v0.py          # MiniMotionLM model + Lightning training loop
train_marginal_lm_v0.py       # wrapper: same model/loop on the marginal dataset

eval_marginal_lm_v0.py        # teacher-forced metrics (accuracy / NLL / perplexity)
eval_joint_lm_v0.py           # teacher-forced metrics for the joint model
eval_marginal_rollout_v0.py   # autoregressive rollout -> ADE / FDE
eval_joint_rollout_v0.py      # single-agent rollout within a joint scene -> ADE / FDE
inspect_joint_vs_marginal.py  # label checkpoints as JOINT vs MARGINAL by sequence length
```

Training writes checkpoints to `checkpoints_joint_lm_v0/`, and the data is expected under `training_20s/` (both created/populated locally, not committed).

## Setup

```bash
git clone https://github.com/henryplas/MiniMotionLM.git
cd MiniMotionLM
```

Dependencies: `numpy`, `tensorflow` (for reading TFRecords), `waymo-open-dataset` (the `scenario_pb2` protos), `torch`, `pytorch-lightning`, `scikit-learn` (`MiniBatchKMeans`), and `matplotlib` (for `temp.py` plots).

```bash
pip install numpy tensorflow waymo-open-dataset-tf-2-12-0 torch pytorch-lightning scikit-learn matplotlib
```

Note: the `waymo-open-dataset` package pins specific TensorFlow versions; pick the variant matching your TF install.

### Data

This project expects **Waymo Open Motion Dataset** 20-second scenario shards. Download them from the [Waymo Open Dataset](https://waymo.com/open/) (registration required) and place the `training_20s.tfrecord-XXXXX-of-01000` files in `./training_20s/`. By default `config_v0.py` uses the first 10 shards; edit `TRAIN_SHARDS` to change the slice.

## Usage

```bash
# 0. Verify the config sees your shards
python sanity_v0_config.py

# 1. Fit the motion codebook (K=256) -> motion_codebook_k256.npz
python motion_codebook.py

# 2. Build the tokenized datasets
python build_marginal_lm_dataset.py   # -> marginal_lm_v0.npz
python build_joint_lm_dataset.py       # -> joint_lm_v0.npz

# 3. Train (checkpoints -> checkpoints_joint_lm_v0/)
python train_joint_lm_v0.py            # joint model
python train_marginal_lm_v0.py         # marginal baseline

# 4. Teacher-forced evaluation
python eval_joint_lm_v0.py     --ckpt checkpoints_joint_lm_v0/<joint_ckpt>.ckpt
python eval_marginal_lm_v0.py  --ckpt checkpoints_joint_lm_v0/<marginal_ckpt>.ckpt

# 5. Rollout (closed-loop) evaluation -> ADE / FDE
python eval_joint_rollout_v0.py    --ckpt checkpoints_joint_lm_v0/<joint_ckpt>.ckpt
python eval_marginal_rollout_v0.py --ckpt checkpoints_joint_lm_v0/<marginal_ckpt>.ckpt

# 6. (optional) identify which checkpoint is joint vs marginal
python inspect_joint_vs_marginal.py
```

Most scripts read defaults from `config_v0.py`; the rollout and eval scripts take CLI flags such as `--num_examples`, `--prefix_motion_len`, and `--horizon`.

## Configuration

All settings live in `config_v0.py`:

| Setting | Value | Description |
|---|---|---|
| Dataset | WOMD `training_20s` | First 10 shards of 1000 |
| Agents per scene | 16 | Ego first, then `tracks_to_predict` |
| Codebook | 256 clusters | k-means over `[dx, dy, Δheading, speed]` |
| Token window | 60 | Motion tokens per agent |
| Vocabulary | 261 | 256 motion + `BOS`/`EOS`/`PAD`/`AGENT_START`/`AGENT_END` |
| Model | `d_model=128`, `4` layers, `4` heads, `dropout=0.1` | Decoder-only Transformer |
| Optimizer | AdamW, `lr=3e-4`, `weight_decay=0.01` | `betas=(0.9, 0.95)` |
| Batch / epochs | `16` / `≤30` | — |

## Limitations & roadmap

This is a v0 baseline, with a few deliberate simplifications worth noting:

- The **joint rollout** advances a single agent autoregressively while holding all other agents at ground truth. This measures joint *modeling* quality but is not yet full multi-agent closed-loop self-play.
- Rollouts use a fixed token prefix rather than the dataset's history/future split, and decode positions by integrating `(dx, dy)` from an origin.
- Data is capped small for fast iteration (hundreds of joint scenes / thousands of marginal examples).

Planned directions:

- Move from open-loop prediction toward **closed-loop planning**, e.g. a Waymax-based multi-agent self-play setup where every agent is driven by the model simultaneously.
- Add **RL fine-tuning** on top of the pretrained motion model.
- Study the open-loop → closed-loop generalization gap directly, using the rollout ADE/FDE as the bridge metric.

## License

_Add a license (e.g. MIT) here._
