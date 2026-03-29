#!/usr/bin/env python3
import os
import json
import random
import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score,
)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
import wandb


# ============================================================
#                         CONFIG
# ============================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

MODEL_NAME = "rafalposwiata/roberta-large-depression"

TRAIN_CSV = "/nfs/home/jtan/experiment2/train_segments.csv"
DEV_CSV   = "/nfs/home/jtan/experiment2/dev_segments.csv"
TEST_CSV  = "/nfs/home/jtan/experiment2/test_segments.csv"

MAX_LEN = 512
BATCH_SIZE = 8
EPOCHS = 30
PATIENCE = 6

OUTPUT_DIR = "roberta_v1_mlp_balanced"
BEST_DIR = os.path.join(OUTPUT_DIR, "best_model")
os.makedirs(BEST_DIR, exist_ok=True)
torch.cuda.empty_cache()


# ============================================================
#                       DATASET
# ============================================================
class TranscriptDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label"].astype(float).tolist()
        self.pids = df["id"].tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float),
            "participant_id": torch.tensor(self.pids[idx], dtype=torch.long),
        }


# ============================================================
#                MLP CLASSIFIER HEAD
# ============================================================
class RobertaMLPClassifier(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Linear(hidden, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 1),
        )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        # Mean pooling over tokens (mask-aware)
        x = out.last_hidden_state                       # [B, T, H]
        m = attention_mask.unsqueeze(-1).float()        # [B, T, 1]
        mean = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)

        logits = self.classifier(mean)
        return logits.squeeze(-1)


# ============================================================
#                PARTICIPANT-LEVEL HELPERS
# ============================================================
def aggregate_by_participant(logits, labels, pids):
    probs = torch.sigmoid(torch.tensor(logits)).numpy()
    labels = np.array(labels)
    pids = np.array(pids)

    part_probs = {}
    part_labels = {}

    for pid, pr, lab in zip(pids, probs, labels):
        pid = int(pid)
        if pid not in part_probs:
            part_probs[pid] = []
            part_labels[pid] = lab
        part_probs[pid].append(pr)

    part_ids = sorted(part_probs.keys())
    final_probs = np.array([np.mean(part_probs[p]) for p in part_ids])
    final_labels = np.array([part_labels[p] for p in part_ids])

    return part_ids, final_labels, final_probs


def compute_metrics(y_true, y_pred, probs):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "auc": roc_auc_score(y_true, probs),
    }


# ============================================================
#      BALANCED ACCURACY THRESHOLD SELECTION
# ============================================================
def find_best_threshold_balanced(logits, labels, pids):
    """Choose threshold maximizing participant-level balanced accuracy."""
    _, p_labels, p_probs = aggregate_by_participant(logits, labels, pids)

    best_thr = 0.5
    best_score = -1.0

    for thr in np.linspace(0.1, 0.9, 17):
        preds = (p_probs >= thr).astype(int)
        score = balanced_accuracy_score(p_labels, preds)
        if score > best_score:
            best_score = score
            best_thr = float(thr)

    return best_thr, float(best_score)


def evaluate(model, loader, criterion):
    model.eval()
    all_logits, all_labels, all_pids = [], [], []
    losses = []

    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(ids, mask)
            loss = criterion(logits, labels)
            losses.append(loss.item())

            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
            all_pids.extend(batch["participant_id"].tolist())

    return (
        float(np.mean(losses)),
        torch.cat(all_logits).numpy(),
        torch.cat(all_labels).numpy(),
        np.array(all_pids),
    )


# ============================================================
#                     MAIN TRAIN LOOP
# ============================================================
def main():
    wandb.init(project="fine-tune-llama2-daicwoz", name="v1_mlp_lr+dropout+freezemore")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_df = pd.read_csv(TRAIN_CSV)
    dev_df   = pd.read_csv(DEV_CSV)
    test_df  = pd.read_csv(TEST_CSV)

    train_ds = TranscriptDataset(train_df, tokenizer, MAX_LEN)
    dev_ds   = TranscriptDataset(dev_df, tokenizer, MAX_LEN)
    test_ds  = TranscriptDataset(test_df, tokenizer, MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    dev_loader   = DataLoader(dev_ds, batch_size=BATCH_SIZE)
    test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE)

    model = RobertaMLPClassifier(MODEL_NAME).to(device)

    # ============================================================
    # Freeze lower layers, train only last 4 Transformer blocks
    # ============================================================
    num_layers = model.encoder.config.num_hidden_layers
    for name, param in model.encoder.named_parameters():
        if "encoder.layer." in name:
            layer_num = int(name.split("encoder.layer.")[1].split(".")[0])
            if layer_num < num_layers - 4:
                param.requires_grad = False

    # ============================================================
    # LOSS FUNCTION
    # ============================================================


    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0], device=device))

    # ============================================================
    # TWO-LEARNING-RATE OPTIMIZER
    # ============================================================
    encoder_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "classifier" in name:
            head_params.append(param)
        else:
            encoder_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": 1e-6, "weight_decay": 0.01},
            {"params": head_params,    "lr": 1e-5, "weight_decay": 0.0},
        ]
    )

    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_val_loss = float("inf")
    best_threshold = 0.5
    patience_counter = 0

    # ============================================================
    #                        TRAINING
    # ============================================================
    for ep in range(1, EPOCHS + 1):
        model.train()
        train_losses = []

        for batch in tqdm(train_loader, desc=f"Epoch {ep}"):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(ids, mask)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            train_losses.append(loss.item())

        train_loss = float(np.mean(train_losses))

        # ========================================================
        #                      VALIDATION
        # ========================================================
        val_loss, val_logits, val_labels, val_pids = evaluate(model, dev_loader, criterion)

        thr, _ = find_best_threshold_balanced(val_logits, val_labels, val_pids)

        _, v_labels, v_probs = aggregate_by_participant(val_logits, val_labels, val_pids)
        v_preds = (v_probs >= thr).astype(int)
        val_metrics = compute_metrics(v_labels, v_preds, v_probs)

        wandb.log({
            "epoch": ep,
            "train/loss": train_loss,
            "val/loss": val_loss,
            "val/accuracy": val_metrics["accuracy"],
            "val/precision": val_metrics["precision"],
            "val/recall": val_metrics["recall"],
            "val/macro_recall": val_metrics["macro_recall"],
            "val/f1": val_metrics["f1"],
            "val/macro_f1": val_metrics["macro_f1"],
            "val/auc": val_metrics["auc"],
            "val/best_threshold": thr,
        })

        print(
            f"Epoch {ep} | Train Loss={train_loss:.4f} | Val Loss={val_loss:.4f} | "
            f"Balanced-Thr={thr:.3f} | F1={val_metrics['f1']:.3f} | Acc={val_metrics['accuracy']:.3f}"
        )

        # ========================================================
        #                   EARLY STOPPING (by val_loss)
        # ========================================================
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_threshold = thr
            patience_counter = 0

            torch.save(model.state_dict(), os.path.join(BEST_DIR, "model.pt"))
            with open(os.path.join(BEST_DIR, "best_threshold.txt"), "w") as f:
                f.write(str(best_threshold))

            print("Saved BEST model")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("Early stopping triggered")
                break

    # ============================================================
    #                       TESTING
    # ============================================================
    print("\nLoading BEST model for testing...")
    best_model = RobertaMLPClassifier(MODEL_NAME).to(device)
    best_model.load_state_dict(torch.load(os.path.join(BEST_DIR, "model.pt"), map_location=device))
    best_model.eval()

    with open(os.path.join(BEST_DIR, "best_threshold.txt"), "r") as f:
        best_threshold = float(f.read().strip())

    test_logits, test_labels, test_pids = [], [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)

            logits = best_model(ids, mask)

            test_logits.append(logits.cpu())
            test_labels.append(batch["labels"])
            test_pids.extend(batch["participant_id"].tolist())

    test_logits = torch.cat(test_logits).numpy()
    test_labels = torch.cat(test_labels).numpy()

    _, p_labels, p_probs = aggregate_by_participant(test_logits, test_labels, test_pids)
    test_preds = (p_probs >= best_threshold).astype(int)
    test_metrics = compute_metrics(p_labels, test_preds, p_probs)
    cm = confusion_matrix(p_labels, test_preds, labels=[0, 1])

    print("\n============= FINAL TEST RESULTS =============")
    print(f"Best threshold: {best_threshold:.3f}")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")

    print("\nConfusion Matrix:")
    print(f"           Pred 0  Pred 1")
    print(f"Actual 0   {cm[0, 0]:6d}  {cm[0, 1]:6d}")
    print(f"Actual 1   {cm[1, 0]:6d}  {cm[1, 1]:6d}")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = {
        "best_threshold": float(best_threshold),
        "metrics": {k: float(v) for k, v in test_metrics.items()},
        "confusion_matrix": cm.tolist(),
    }
    with open(os.path.join(OUTPUT_DIR, "test_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    wandb.log({
        "test/accuracy": test_metrics["accuracy"],
        "test/precision": test_metrics["precision"],
        "test/recall": test_metrics["recall"],
        "test/macro_recall": test_metrics["macro_recall"],
        "test/f1": test_metrics["f1"],
        "test/macro_f1": test_metrics["macro_f1"],
        "test/auc": test_metrics["auc"],
        "test/best_threshold": best_threshold,
    })


if __name__ == "__main__":
    main()
