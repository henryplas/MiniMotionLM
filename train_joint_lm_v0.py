import os
import argparse
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import pytorch_lightning as pl

from config_v0 import (
    BASE_DIR,
    BATCH_SIZE,
    LR,
    WEIGHT_DECAY,
    MAX_EPOCHS,
    NUM_WORKERS,
    D_MODEL,
    N_LAYERS,
    N_HEADS,
    DROPOUT,
)


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------

class JointLMDataset(Dataset):
    def __init__(self, npz_path: str, overfit_n: Optional[int] = None):
        self.npz_path = npz_path
        data = np.load(npz_path, allow_pickle=True)

        self.input_ids = data["input_ids"].astype(np.int64)   # [B, S]
        self.loss_mask = data["loss_mask"].astype(np.bool_)   # [B, S]
        self.lengths = data["lengths"].astype(np.int64)       # [B]

        self.vocab_size = int(data["vocab_size"][0]) if "vocab_size" in data else None
        self.pad_id = int(data["pad_id"][0]) if "pad_id" in data else None

        if overfit_n is not None:
            overfit_n = min(overfit_n, self.input_ids.shape[0])
            self.input_ids = self.input_ids[:overfit_n]
            self.loss_mask = self.loss_mask[:overfit_n]
            self.lengths = self.lengths[:overfit_n]

    def __len__(self):
        return self.input_ids.shape[0]

    def __getitem__(self, idx):
        return {
            "input_ids": torch.from_numpy(self.input_ids[idx]),
            "loss_mask": torch.from_numpy(self.loss_mask[idx]),
            "length": torch.tensor(self.lengths[idx], dtype=torch.long),
        }


def make_loader(ds: JointLMDataset, batch_size: int, num_workers: int, shuffle: bool = True):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


# --------------------------------------------------------------------------------------
# Model: small GPT-style decoder-only transformer
# --------------------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        B, S, D = x.shape
        attn_mask = torch.triu(torch.ones(S, S, device=x.device, dtype=torch.bool), diagonal=1)
        out, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)
        return self.drop(out)


class MLP(nn.Module):
    def __init__(self, d_model: int, dropout: float, expansion: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(d_model, expansion * d_model)
        self.fc2 = nn.Linear(expansion * d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniMotionLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        dropout: float,
        pad_id: int,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, n_heads, dropout) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor):
        B, S = input_ids.shape
        if S > self.max_seq_len:
            raise ValueError(f"Sequence length {S} exceeds max_seq_len {self.max_seq_len}")

        pos = torch.arange(0, S, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        x = self.drop(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.ln_f(x)
        return self.head(x)


# --------------------------------------------------------------------------------------
# Lightning module
# --------------------------------------------------------------------------------------

class MotionLMModule(pl.LightningModule):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        pad_id: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        dropout: float,
        lr: float,
        weight_decay: float,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.model = MiniMotionLM(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
            pad_id=pad_id,
        )

    def forward(self, input_ids):
        return self.model(input_ids)

    def training_step(self, batch, batch_idx):
        input_ids = batch["input_ids"]
        loss_mask = batch["loss_mask"]

        x = input_ids[:, :-1]
        y = input_ids[:, 1:]
        label_mask = loss_mask[:, 1:]

        logits = self.model(x)

        B, S1, V = logits.shape
        logits_f = logits.reshape(B * S1, V)
        y_f = y.reshape(B * S1)
        m_f = label_mask.reshape(B * S1)

        if m_f.any():
            loss = F.cross_entropy(logits_f[m_f], y_f[m_f])
        else:
            loss = torch.zeros((), device=self.device, requires_grad=True)

        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
            betas=(0.9, 0.95),
        )


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", type=str, default=os.path.join(BASE_DIR, "joint_lm_v0.npz"))
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max_epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--num_workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--overfit_n", type=int, default=None)

    parser.add_argument("--d_model", type=int, default=D_MODEL)
    parser.add_argument("--n_layers", type=int, default=N_LAYERS)
    parser.add_argument("--n_heads", type=int, default=N_HEADS)
    parser.add_argument("--dropout", type=float, default=DROPOUT)

    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)

    parser.add_argument("--grad_clip", type=float, default=1.0)

    # Precision default: avoid fp16 on CPU warnings
    default_precision = "16-mixed" if torch.cuda.is_available() else "bf16-mixed"
    parser.add_argument("--precision", type=str, default=default_precision)

    args = parser.parse_args()

    data_path = args.data
    if not os.path.isabs(data_path):
        data_path = os.path.join(os.getcwd(), data_path)

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Could not find dataset file: {data_path}. "
            f"Run build_joint_lm_dataset.py first."
        )

    ds = JointLMDataset(data_path, overfit_n=args.overfit_n)
    loader = make_loader(ds, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=True)

    if ds.vocab_size is None or ds.pad_id is None:
        raise RuntimeError("Missing vocab_size/pad_id in NPZ metadata.")

    max_seq_len = ds.input_ids.shape[1]

    module = MotionLMModule(
        vocab_size=ds.vocab_size,
        max_seq_len=max_seq_len,
        pad_id=ds.pad_id,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    ckpt_dir = os.path.join(os.getcwd(), "checkpoints_joint_lm_v0")
    os.makedirs(ckpt_dir, exist_ok=True)

    checkpoint_cb = pl.callbacks.ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="minimotionlm-{epoch:02d}-{train_loss_epoch:.4f}",
        save_top_k=2,
        monitor="train_loss_epoch",
        mode="min",
    )

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="auto",
        devices="auto",
        precision=args.precision,
        gradient_clip_val=args.grad_clip,
        callbacks=[checkpoint_cb],
        log_every_n_steps=10,
        enable_progress_bar=True,
    )

    trainer.fit(module, loader)

    print(f"Checkpoints saved to: {ckpt_dir}")


if __name__ == "__main__":
    main()
