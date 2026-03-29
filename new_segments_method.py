#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer

# ============================================================
# CONFIG
# ============================================================
TRANSCRIPT_DIR = "/nfs/scratch/jtan/daicwoz_participant1/participant_transcripts"
META_CSV = "/nfs/scratch/jtan/daicwoz_participant1/run/meta_info_clean.csv"

OUT_DIR = "/nfs/home/jtan/experiment2"
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_OUT = os.path.join(OUT_DIR, "train_segments.csv")
DEV_OUT   = os.path.join(OUT_DIR, "dev_segments.csv")
TEST_OUT  = os.path.join(OUT_DIR, "test_segments.csv")

MODEL_NAME = "rafalposwiata/roberta-large-depression"

MAX_LEN = 512
STRIDE = 384

# ============================================================
# LOAD TOKENIZER
# ============================================================
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print("Tokenizer loaded.")

# ============================================================
# LOAD META INFO
# ============================================================
meta_df = pd.read_csv(META_CSV)

meta_df["participant"] = meta_df["participant"].astype(str)
meta_df["target"] = meta_df["target"].astype(int)
meta_df["subset"] = meta_df["subset"].str.lower()

meta_map = {
    row["participant"]: {
        "label": row["target"],
        "subset": row["subset"]
    }
    for _, row in meta_df.iterrows()
}

# ============================================================
# SLIDING WINDOW SEGMENTATION
# ============================================================
def segment_text(text, max_len, stride):
    """
    Returns list of token-id chunks
    """
    tokens = tokenizer.encode(
        text,
        add_special_tokens=True,
        truncation=False
    )

    chunks = []
    seg_id = 0

    for start in range(0, len(tokens), stride):
        end = start + max_len
        chunk = tokens[start:end]
        if len(chunk) < 10:  # discard extremely short tail
            continue
        chunks.append((seg_id, chunk))
        seg_id += 1

    return chunks

# ============================================================
# PROCESS ALL PARTICIPANTS
# ============================================================
train_rows, dev_rows, test_rows = [], [], []

txt_files = sorted(Path(TRANSCRIPT_DIR).glob("*.txt"))

print(f"Found {len(txt_files)} transcript files.")

for txt_path in tqdm(txt_files, desc="Segmenting transcripts"):
    pid = txt_path.stem

    if pid not in meta_map:
        print(f"[WARN] participant {pid} not in meta_info, skipped.")
        continue

    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read().strip()

    if not text:
        print(f"[WARN] empty transcript {pid}, skipped.")
        continue

    label = meta_map[pid]["label"]
    subset = meta_map[pid]["subset"]

    segments = segment_text(text, MAX_LEN, STRIDE)

    for seg_id, token_ids in segments:
        # Decode back to text for Roberta input
        seg_text = tokenizer.decode(token_ids, skip_special_tokens=True)

        row = {
            "id": pid,
            "segment_id": seg_id,
            "text": seg_text,
            "label": label
        }

        if subset == "train":
            train_rows.append(row)
        elif subset == "dev":
            dev_rows.append(row)
        elif subset == "test":
            test_rows.append(row)
        else:
            raise ValueError(f"Unknown subset: {subset}")

# ============================================================
# SAVE CSV FILES
# ============================================================
train_df = pd.DataFrame(train_rows)
dev_df   = pd.DataFrame(dev_rows)
test_df  = pd.DataFrame(test_rows)

train_df.to_csv(TRAIN_OUT, index=False)
dev_df.to_csv(DEV_OUT, index=False)
test_df.to_csv(TEST_OUT, index=False)

print("=" * 60)
print("Segmentation finished.")
print(f"Train segments: {len(train_df)} → {TRAIN_OUT}")
print(f"Dev segments:   {len(dev_df)} → {DEV_OUT}")
print(f"Test segments:  {len(test_df)} → {TEST_OUT}")
print("=" * 60)

