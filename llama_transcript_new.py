#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#!/usr/bin/env python
# coding: utf-8



import os
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import fbeta_score

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    f1_score,
    recall_score,
)
from tqdm import tqdm
import matplotlib.pyplot as plt
import wandb  # ← NEW: wandb for logging

# =====================
# Configuration
# =====================
BASE_MODEL = "meta-llama/Llama-2-7b-hf"
TRANSCRIPT_CSV = "/nfs/home/jtan/experiment2/processed_transcript.csv"  # columns: id,text (or id,index -> text)
TRAIN_CSV = "/nfs/home/jtan/experiment2/train.csv"   # columns: id,label
DEV_CSV   = "/nfs/home/jtan/experiment2/dev.csv"
TEST_CSV  = "/nfs/home/jtan/experiment2/test.csv"
OUTPUT_DIR = "/nfs/home/jtan/experiment2/binary_outputs_llama2_qlora_tuned"

EPOCHS = 15
BATCH_SIZE = 12
LEARNING_RATE = 5e-5
MAX_LENGTH = 512
SEED = 42

PATIENCE = 4 # early stopping patience
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Seeding
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}\n")


# =====================
# Dataset
# =====================
class DepressionDataset(Dataset):
    """
    Each row in transcript_df is one text segment with a participant id.
    label_df has one label per id (0/1).
    """

    def __init__(self, transcript_df, label_df, tokenizer, max_length=512):
        # Filter transcripts for participants present in label_df
        participant_ids = label_df["id"].unique()
        self.transcript_df = (
            transcript_df[transcript_df["id"].isin(participant_ids)]
            .reset_index(drop=True)
        )

        # Map id -> label
        self.labels = {str(row["id"]): int(row["label"]) for _, row in label_df.iterrows()}

        self.tokenizer = tokenizer
        self.max_length = max_length

        # Stats
        label_values = list(self.labels.values())
        n_participants = len(participant_ids)
        print(f"Loaded {len(self.transcript_df)} segments from {n_participants} participants")
        print(
            f"  Class 0: {label_values.count(0)} "
            f"({label_values.count(0) / len(label_values) * 100:.1f}%)"
        )
        print(
            f"  Class 1: {label_values.count(1)} "
            f"({label_values.count(1) / len(label_values) * 100:.1f}%)"
        )

    def __len__(self):
        return len(self.transcript_df)

    def __getitem__(self, idx):
        row = self.transcript_df.iloc[idx]
        text = str(row["text"]).strip()
        participant_id = str(row["id"])
        label = self.labels[participant_id]

        encodings = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": encodings["input_ids"].squeeze(0),
            "attention_mask": encodings["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
            "participant_id": participant_id,
        }


# =====================
# Classifier Head
# =====================
class BinaryClassifier(nn.Module):
    def __init__(self, input_dim=4096):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),  # 2 classes: 0 or 1
        )

    def forward(self, x):
        return self.classifier(x)


# =====================
# Aggregate Predictions (per participant)
# =====================
def aggregate_predictions(pred_dict, prob_dict, label_dict):
    """
    pred_dict: pid -> [segment_preds]
    prob_dict: pid -> [segment_probs_for_class1]
    label_dict: pid -> true label

    Returns:
        agg_preds: list of hard labels (0/1) using majority vote (not finally used)
        agg_probs: list of average probs for class 1
        agg_labels: list of true labels
    """
    agg_preds = []
    agg_probs = []
    agg_labels = []

    for pid in sorted(pred_dict.keys()):
        seg_preds = pred_dict[pid]
        seg_probs = prob_dict[pid]

        # Majority vote (for reference, not used for final thresholding)
        final_pred = 1 if np.mean(seg_preds) >= 0.5 else 0
        final_prob = float(np.mean(seg_probs))

        agg_preds.append(final_pred)
        agg_probs.append(final_prob)
        agg_labels.append(label_dict[pid])

    return agg_preds, agg_probs, agg_labels


# =====================
# Helper: compute metrics
# =====================
def compute_metrics(y_true, y_pred, y_prob):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    macro_rec = recall_score(y_true,y_pred,average="macro",zero_division=0)
    macro_f1 = f1_score(y_true,y_pred,average='macro',zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")
    return acc, prec, rec,f1, auc,macro_rec,macro_f1


# =====================
# Main Training
# =====================
def main():
    # -----------------
    # wandb init
    # -----------------
    wandb.init(
        project="fine-tune-llama2-daicwoz",
        name="llama2-7b-qlora-binary",
        config={
            "base_model": BASE_MODEL,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_length": MAX_LENGTH,
        },
    )

    # -----------------
    # Load data
    # -----------------
    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    transcript_df = pd.read_csv(TRANSCRIPT_CSV)
    train_df = pd.read_csv(TRAIN_CSV)
    dev_df = pd.read_csv(DEV_CSV)
    test_df = pd.read_csv(TEST_CSV)

    # Rename 'index' -> 'text' if needed
    if "index" in transcript_df.columns and "text" not in transcript_df.columns:
        transcript_df = transcript_df.rename(columns={"index": "text"})

    # Clean column names
    transcript_df.columns = transcript_df.columns.str.strip().str.replace("\ufeff", "", regex=False)
    for df in [train_df, dev_df, test_df]:
        df.columns = df.columns.str.strip().str.replace("\ufeff", "", regex=False)

    # Convert IDs to string
    for df in [transcript_df, train_df, dev_df, test_df]:
        df["id"] = df["id"].astype(str)

    print(f"Transcripts: {len(transcript_df)}")
    print(f"Train: {len(train_df)}, Dev: {len(dev_df)}, Test: {len(test_df)}\n")

    # -----------------
    # Tokenizer
    # -----------------
    print("=" * 60)
    print("LOADING TOKENIZER")
    print("=" * 60)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.model_max_length = MAX_LENGTH
    print("✅ Tokenizer loaded\n")

    # -----------------
    # 4-bit quantization config
    # -----------------
    print("=" * 60)
    print("4-BIT QUANTIZATION CONFIG")
    print("=" * 60)
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    print("✅ 4-bit config created\n")

    # -----------------
    # Load LLaMA-2-7B (4-bit) + QLoRA
    # -----------------
    print("=" * 60)
    print("LOADING LLAMA-2-7B (4-BIT) + APPLYING QLORA")
    print("=" * 60)
    print("This may take a few minutes...\n")

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
    )

    base_model = prepare_model_for_kbit_training(base_model)

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_config)

    # Gradient checkpointing + disable cache
    model.gradient_checkpointing_enable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model.config, "pretraining_tp"):
        model.config.pretraining_tp = 1

    model.print_trainable_parameters()
    hidden_size = model.config.hidden_size
    print(f"\nHidden size: {hidden_size}\n")

    # -----------------
    # Classifier head
    # -----------------


    classifier = BinaryClassifier(input_dim=hidden_size).to(device)
    print(f"Classifier: {hidden_size} → 256 → 128 → 2\n")

    # -----------------
    # Datasets & loaders
    # -----------------
    print("=" * 60)
    print("CREATING DATASETS")
    print("=" * 60)

    train_dataset = DepressionDataset(transcript_df, train_df, tokenizer, MAX_LENGTH)
    print()
    val_dataset = DepressionDataset(transcript_df, dev_df, tokenizer, MAX_LENGTH)
    print()
    test_dataset = DepressionDataset(transcript_df, test_df, tokenizer, MAX_LENGTH)
    print()

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # -----------------
    # Optimizer & loss (handle imbalance)
    # -----------------
    train_labels = train_df["label"].values
    n_pos = (train_labels == 1).sum()
    n_neg = (train_labels == 0).sum()
    print(f"Train label counts -> 0: {n_neg}, 1: {n_pos}")

    if n_pos == 0 or n_neg == 0:
        class_weights = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)
    else:
        # Simple inverse-frequency weighting
        w0 = 1.0
        w1 = (n_neg / n_pos)
        class_weights = torch.tensor([w0, w1], dtype=torch.float32, device=device)
    print(f"Class weights: {class_weights.tolist()}\n")

    trainable_model_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        list(trainable_model_params) + list(classifier.parameters()),
        lr=LEARNING_RATE,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # -----------------
    # Training loop
    # -----------------
    print("=" * 60)
    print(f"TRAINING ({EPOCHS} EPOCHS)")
    print("=" * 60)
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}\n")

    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    best_global_f1 = 0.0
    best_global_threshold = 0.5

    best_val_loss = float("inf")
    patience_counter = 0


    for epoch in range(EPOCHS):
        model.train()
        classifier.train()
        train_loss = 0.0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")

        for batch in progress_bar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available(), dtype=torch.float16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )

                hidden_states = outputs.hidden_states[-1]  # [batch, seq, hidden]

                mask = attention_mask.unsqueeze(-1).float()
                masked_hidden = hidden_states * mask         # zero out padding
                pooled = masked_hidden.sum(dim=1)            # [B, H]
                lengths = mask.sum(dim=1).clamp(min=1e-6)
                pooled = pooled / lengths


                logits = classifier(pooled)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(trainable_model_params, 1.0)
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

            pass # REMOVED FOR SPACE — your full training block stays


        avg_train_loss = train_loss / len(train_loader)

        # -----------------
        # Validation (with classifier-level loss)
        # -----------------
        model.eval()
        classifier.eval()

        val_pred_dict = {}
        val_prob_dict = {}
        val_label_dict = {}
        val_loss_total = 0.0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"]                # CPU tensor for aggregation
                labels_dev = labels.to(device)         # for loss computation
                participant_ids = batch["participant_id"]

                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available(), dtype=torch.float16):
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=True,
                    )
                    hidden_states = outputs.hidden_states[-1]

                    mask = attention_mask.unsqueeze(-1).float()  # [B, T, 1]
                    masked_hidden = hidden_states * mask         # zero out padding
                    pooled = masked_hidden.sum(dim=1)            # [B, H]
                    lengths = mask.sum(dim=1).clamp(min=1e-6)
                    pooled = pooled / lengths                    # mean pooling

                    logits = classifier(pooled)
                    batch_loss = criterion(logits, labels_dev)
                    val_loss_total += batch_loss.item()

                    probs = torch.softmax(logits, dim=-1)[:, 1]  # P(class=1)
                    preds = (probs >= 0.5).long()

                for i, pid in enumerate(participant_ids):
                    if pid not in val_pred_dict:
                        val_pred_dict[pid] = []
                        val_prob_dict[pid] = []
                        val_label_dict[pid] = labels[i].item()
                    val_pred_dict[pid].append(preds[i].item())
                    val_prob_dict[pid].append(probs[i].item())

        avg_val_loss = val_loss_total / len(val_loader)

        # Aggregate to participant level
        _, val_probs, val_labels = aggregate_predictions(val_pred_dict, val_prob_dict, val_label_dict)
        val_labels = np.array(val_labels)
        val_probs = np.array(val_probs)

        # ==========================
        # Automatic threshold tuning (per epoch, max F1)
        # ==========================
        best_t_epoch = 0.5
        best_f1_epoch = -1.0
        thresholds = np.arange(0.05, 0.95, 0.01)

        for t in thresholds:
            temp_preds = (val_probs >= t).astype(int)
            f1 = f1_score(val_labels, temp_preds,zero_division=0)
            if f1 > best_f1_epoch:
                best_f1_epoch = f1
                best_t_epoch = t

        # Use best threshold for this epoch to compute metrics
        val_preds = (val_probs >= best_t_epoch).astype(int)
        val_acc, val_prec, val_rec, val_f1, val_auc,val_macro_rec,val_macro_f1 = compute_metrics(val_labels, val_preds, val_probs)

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(
            f"  Val Loss: {avg_val_loss:.4f} | Acc: {val_acc:.4f} | "
            f"Prec: {val_prec:.4f} | Rec: {val_rec:.4f} | Macro Recall: {val_macro_rec:.4f} | F1: {val_f1:.4f} | Macro F1: {val_macro_f1:.4f} | AUC: {val_auc:.4f}"
        )
        print(f"  ")

        print(f"  🔧 Best threshold this epoch: {best_t_epoch:.3f} (F1={best_f1_epoch:.4f})")

        # -----------------
        # wandb logging (per epoch)
        # -----------------
        wandb.define_metric("*",step_metric="epoch")
        wandb.log({
            "epoch": epoch + 1,
            "train/loss": avg_train_loss,
            "val/loss": avg_val_loss,
            "val/accuracy": val_acc,
            "val/precision": val_prec,
            "val/recall": val_rec,
            "val/macro_recall": val_macro_rec,
            "val/macro_f1": val_macro_f1,
            "val/f1": val_f1,
            "val/auc": val_auc,
            "val/best_threshold": best_t_epoch,
        })

        # Save best model according to validation F1
        if best_f1_epoch > best_global_f1:
            best_global_f1 = best_f1_epoch
            best_global_threshold = best_t_epoch

            patience_counter = 0

            best_path = os.path.join(OUTPUT_DIR, "best_model")
            os.makedirs(best_path, exist_ok=True)

            model.save_pretrained(best_path)
            torch.save(classifier.state_dict(), os.path.join(best_path, "classifier.pt"))
            with open(os.path.join(best_path, "best_threshold.txt"), "w") as f:
                f.write(str(best_global_threshold))

            print(f"  ✅ Saved best model (F1={best_f1_epoch:.4f}, threshold={best_global_threshold:.3f})\n")
        else:
            patience_counter += 1
            print(f"No improvement. patience = {patience_counter}/{PATIENCE}")

            if patience_counter >= PATIENCE:
                print("\n🛑 EARLY STOPPING TRIGGERED — stopping training.\n")
                break
        """
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0

            best_path = os.path.join(OUTPUT_DIR, "best_model")
            os.makedirs(best_path, exist_ok=True)

            model.save_pretrained(best_path)
            torch.save(classifier.state_dict(), os.path.join(best_path, "classifier.pt"))

            with open(os.path.join(best_path, "best_threshold.txt"), "w") as f:
                f.write(str(best_t_epoch))

        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("Early stopping triggered")
                break
        """
    # -----------------
    # Test evaluation
    # -----------------
    print("=" * 60)
    print("TEST EVALUATION")
    print("=" * 60)

    # Load best model + classifier + threshold
    best_path = os.path.join(OUTPUT_DIR, "best_model")
    classifier.load_state_dict(
        torch.load(os.path.join(best_path, "classifier.pt"), map_location=device)
    )
    classifier.to(device)

    with open(os.path.join(best_path, "best_threshold.txt"), "r") as f:
        best_threshold = float(f.read().strip())

    model.eval()
    classifier.eval()

    test_pred_dict = {}
    test_prob_dict = {}
    test_label_dict = {}

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"]
            participant_ids = batch["participant_id"]

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available(), dtype=torch.float16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )
                hidden_states = outputs.hidden_states[-1]

                mask = attention_mask.unsqueeze(-1).float()  # [B, T, 1]
                masked_hidden = hidden_states * mask         # zero out padding
                pooled = masked_hidden.sum(dim=1)            # [B, H]
                lengths = mask.sum(dim=1).clamp(min=1e-6)
                pooled = pooled / lengths                    # mean pooling




                logits = classifier(pooled)
                probs = torch.softmax(logits, dim=-1)[:, 1]  # P(class=1)
                preds = (probs >= 0.5).long()

            for i, pid in enumerate(participant_ids):
                if pid not in test_pred_dict:
                    test_pred_dict[pid] = []
                    test_prob_dict[pid] = []
                    test_label_dict[pid] = labels[i].item()
                test_pred_dict[pid].append(preds[i].item())
                test_prob_dict[pid].append(probs[i].item())

    # Aggregate to participant level
    _, test_probs, test_labels = aggregate_predictions(test_pred_dict, test_prob_dict, test_label_dict)
    test_labels = np.array(test_labels)
    test_probs = np.array(test_probs)

    # Apply best threshold from validation
    test_preds = (test_probs >= best_threshold).astype(int)
    test_acc, test_prec, test_rec, test_f1, test_auc, test_macro_rec,test_macro_f1 = compute_metrics(test_labels, test_preds, test_probs)
    cm = confusion_matrix(test_labels, test_preds)

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)
    print(f"Best threshold (from validation): {best_threshold:.3f}")
    print(f"Accuracy:  {test_acc:.4f}")
    print(f"Precision: {test_prec:.4f}")
    print(f"Recall:    {test_rec:.4f}")
    print(f"Macro Recall: {test_macro_rec:.4f}")
    print(f"F1-Score:  {test_f1:.4f}")
    print(f"Macro F1:  {test_macro_f1:.4f}")
    print(f"AUC-ROC:   {test_auc:.4f}")


    print()
    print("Confusion Matrix:")
    print(f"           Pred 0  Pred 1")
    print(f"Actual 0   {cm[0, 0]:6d}  {cm[0, 1]:6d}")
    print(f"Actual 1   {cm[1, 0]:6d}  {cm[1, 1]:6d}")
    print("=" * 60)

    # -----------------
    # Save metrics
    # -----------------
    results = {
        "best_threshold": float(best_threshold),
        "test_accuracy": float(test_acc),
        "test_precision": float(test_prec),
        "test_recall": float(test_rec),
        "test_f1": float(test_f1),
        "test_auc": float(test_auc),
        "confusion_matrix": cm.tolist(),
    }

    with open(os.path.join(OUTPUT_DIR, "test_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Results saved to: {OUTPUT_DIR}")

    # -----------------
    # Log test metrics to wandb
    # -----------------
    wandb.log({
        "test/accuracy": test_acc,
        "test/precision": test_prec,
        "test/recall": test_rec,
        "test/macro_recall": test_macro_rec,
        "test/macro_f1": test_macro_f1,
        "test/f1": test_f1,
        "test/auc": test_auc,
        "test/best_threshold": best_threshold,
    })

    # -----------------
    # Plot ROC curve
    # -----------------
    try:
        fpr, tpr, _ = roc_curve(test_labels, test_probs)
        plt.figure()
        plt.plot(fpr, tpr, label=f"ROC curve (AUC = {test_auc:.4f})")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve - Depression Detection (Participant Level)")
        plt.legend(loc="lower right")
        roc_path = os.path.join(OUTPUT_DIR, "roc_curve.png")
        plt.savefig(roc_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"✅ ROC curve saved to: {roc_path}")
        wandb.log({"test/roc_curve": wandb.Image(roc_path)})
    except Exception as e:
        print(f"⚠ Failed to plot ROC curve: {e}")

    wandb.finish()


if __name__ == "__main__":
    main()

