#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import re
import json
from pathlib import Path
from collections import Counter,defaultdict

import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt


from transformers import AutoTokenizer

    
TRANSCRIPT_DIR = "/nfs/scratch/jtan/daicwoz_participant1/participant_transcripts"
META_CSV = "/nfs/scratch/jtan/daicwoz_participant1/run/meta_info_clean.csv"
NRC_LEXICON_NAME = "/nfs/home/jtan/lexicons/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt"
OUT_DIR = "/nfs/home/jtan/experiment2/eda_outputs_nrc"


TOKENIZER_NAME = "rafalposwiata/roberta-large-depression"

os.makedirs(OUT_DIR, exist_ok=True)


# REGEX & LEXICAL LISTS
TAG_RE = re.compile(r"<[^>]+>") # remove <laughter>,<cough>...
MULTISPACE_RE = re.compile(r"\s+")

WORD_RE = re.compile(r"[a-zA-Z]+")  # words like don't, i'm
SENT_SPLIT_RE = re.compile(r"[.!?]+")

FIRST_PERSON_SING = {"i", "me", "my", "mine", "myself"}
NEGATIONS = {"not", "no", "never", "none", "nothing", "n't"}



def clean_text(text: str) -> str:
    text = text.replace("\ufeff", " ")
    text = TAG_RE.sub(" ",text)
    text = text.lower()
    text = MULTISPACE_RE.sub(" ",text).strip()
    return text


def word_tokens(text: str):
    return WORD_RE.findall(text)

def safe_div(a, b):
    return float(a) / float(b) if b else 0.0

# load NRC Lexicon
def load_nrc(path):
    """
    Returns:
    word -> set(emotions)
    """
    lex = defaultdict(set)
    with open(path,"r",encoding="utf-8") as f:
        for line in f:
            w,emo,flag = line.strip().split("\t")
            if int(flag) == 1:
                lex[w].add(emo)
    return lex

NRC = load_nrc(NRC_LEXICON_NAME)
NRC_EMOTIONS = sorted({
    "anger","anticipation","disgust","fear",
    "joy","sadness","surprise","trust",
    "positive","negative"
})

print(f"[OK] Loaded NRC lexicon with {len(NRC)} words")

# main

def main():


    meta = pd.read_csv(META_CSV)
    #meta.columns = meta.columns.str.strip()
    meta["participant"] = meta["participant"].astype(str)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)
    print(f"[OK] Loaded tokenizer: {TOKENIZER_NAME}")



    rows = []
    missing = 0

    for _, r in meta.iterrows():
        pid = r["participant"]
        target = int(r["target"])
        subset = r["subset"]

        txt_path = Path(TRANSCRIPT_DIR) / f"{pid}.txt"
        if not txt_path.exists():
            missing += 1
            continue

        raw = txt_path.read_text(errors="ignore")
        text = clean_text(raw)

        # basic stats
        #sents = sent_count(text)
        words = word_tokens(text)
        n_words = len(words)
        uniq_words = len(set(words))
        #avg_sent_len = safe_div(n_words, sents)


        ttr = safe_div(uniq_words, n_words)

        subword_count = len(tokenizer.encode(text, add_special_tokens=False))

        # psycholinguistic counts (ratios also useful)
        cnt = Counter(words)

        fps_cnt = sum(cnt[w] for w in FIRST_PERSON_SING if w in cnt)
        negation_cnt = sum(cnt[w] for w in NEGATIONS if w in cnt)

        # NRC emotion counts
        emo_counts = Counter()
        for w in words:
            if w in NRC:
                emo_counts.update(NRC[w])

        # normalize by word count
        emo_ratios = {f"{e}_ratio": safe_div(emo_counts[e], n_words) for e in NRC_EMOTIONS}

        row = {
            "participant": pid,
            "subset": subset,
            "target": target,


            "word_count": n_words,
            "unique_word_count": uniq_words,

            "subword_count": subword_count,
            "ttr": ttr,

            "first_person_sing_count": fps_cnt,
            "first_person_sing_ratio": safe_div(fps_cnt, n_words),

            "negation_count": negation_cnt,
            "negation_ratio": safe_div(negation_cnt, n_words),
        }

        # add NRC
        for e in NRC_EMOTIONS:
            row[f"{e}_count"] = emo_counts[e]
            row[f"{e}_ratio"] = emo_ratios[f"{e}_ratio"]

        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(Path(OUT_DIR) / "participant_stats_with_nrc.csv", index=False)
    print(f"[OK] Saved participant stats")

    if missing:
        print(f"[WARN] Missing transcripts: {missing}")

    # =====================================================
    # GROUP SUMMARY
    # =====================================================
    summary = df.groupby("target").mean(numeric_only=True)
    summary.to_csv(Path(OUT_DIR) / "group_summary_with_nrc.csv")
    print("[OK] Saved group summary")

    # =====================================================
    # PLOTS (KEY FOR PAPER)
    # =====================================================
    def boxplot(col, title):
        plt.figure()
        df.boxplot(column=col, by="target")
        plt.title(title)
        plt.suptitle("")
        plt.tight_layout()
        plt.savefig(Path(OUT_DIR) / f"box_{col}.png", dpi=200)
        plt.close()

    for e in ["negative_ratio", "positive_ratio", "sadness_ratio", "joy_ratio", "fear_ratio","anticipation_ratio","anger_ratio","disgust_ratio","surprise_ratio","trust_ratio"]:
        boxplot(e, f"{e} by depression label")

    print("[OK] Saved NRC plots")

    print("\n===== QUICK CHECK =====")
    print(df.groupby("target")["participant"].nunique())
    print(df.groupby("target")["negative_ratio"].mean())
    print(df.groupby("target")["first_person_sing_ratio"].mean())


if __name__ == "__main__":
    main()
