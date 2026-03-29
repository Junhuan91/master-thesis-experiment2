#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import pandas as pd
import os

print("Creating train/dev/test csv files")

BASE_DIR = '/nfs/home/jtan/experiment2'

TRANSCRIPT_FILE = os.path.join(BASE_DIR, 'processed_transcript.csv')
TRAIN_SPLIT_FILE = os.path.join(BASE_DIR,'train_split.csv')
DEV_SPLIT_FILE = os.path.join(BASE_DIR,'dev_split.csv')
TEST_SPLIT_FILE = os.path.join(BASE_DIR,'test_split.csv')

TRAIN_OUTPUT = os.path.join(BASE_DIR, 'train.csv')
DEV_OUTPUT = os.path.join(BASE_DIR, 'dev.csv')
TEST_OUTPUT = os.path.join(BASE_DIR, 'test.csv')

transcript_df = pd.read_csv(TRANSCRIPT_FILE)
print(f"load transcripts: {len(transcript_df)} rows")
print(f"Columns: {list(transcript_df.columns)}")

if 'index' in transcript_df.columns:
    transcript_df.rename(columns={'index':'text'},inplace = True)
    print("renamed 'index' to 'text'")
    
train_split_df = pd.read_csv(TRAIN_SPLIT_FILE)
dev_split_df = pd.read_csv(DEV_SPLIT_FILE)
test_split_df = pd.read_csv(TEST_SPLIT_FILE)

print(f"train split: {len(train_split_df)} participants")
print(f"dev split: {len(dev_split_df)} participants")
print(f"test split: {len(test_split_df)} participants")

print("sample transcript data")
print(transcript_df.head(2))

print("sample split data")
print(train_split_df.head(2))

print("Merging transcripts with labels")

def create_dataset(transcript_df, split_df, split_name):
    merged_df = transcript_df.merge(split_df,left_on ='id',right_on='Participant_ID',how='inner')
    merged_df = merged_df[['id','text','PHQ_Binary']]
    merged_df.rename(columns={'PHQ_Binary':'label'},inplace=True)
    assert merged_df['label'].isin([0,1]).all(),f"Labels in {split_name} are not 0/1!"
    
    return merged_df

train_df = create_dataset(transcript_df,train_split_df,'train')
dev_df = create_dataset(transcript_df,dev_split_df,'dev')
test_df = create_dataset(transcript_df,test_split_df,'test')

print(f"Train dataset: {len(train_df)} samples")
print(f"Dev dataset: {len(dev_df)} samples")
print(f"Test dataset: {len(test_df)} samples")

# Check for participant overlap (CRITICAL!)
train_ids = set(train_df['id'].unique())
dev_ids = set(dev_df['id'].unique())
test_ids = set(test_df['id'].unique())

print(f"\nUnique participants:")
print(f"  Train: {len(train_ids)}")
print(f"  Dev:   {len(dev_ids)}")
print(f"  Test:  {len(test_ids)}")

# Check for overlap
train_dev_overlap = train_ids & dev_ids
train_test_overlap = train_ids & test_ids
dev_test_overlap = dev_ids & test_ids

print(f"\nChecking for data leakage:")
print(f"  Train-Dev overlap:  {len(train_dev_overlap)} participants")
print(f"  Train-Test overlap: {len(train_test_overlap)} participants")
print(f"  Dev-Test overlap:   {len(dev_test_overlap)} participants")

if len(train_dev_overlap) > 0:
    print(f"WARNING: Train-Dev overlap detected: {train_dev_overlap}")
if len(train_test_overlap) > 0:
    print(f"WARNING: Train-Test overlap detected: {train_test_overlap}")
if len(dev_test_overlap) > 0:
    print(f"WARNING: Dev-Test overlap detected: {dev_test_overlap}")

if len(train_dev_overlap) == 0 and len(train_test_overlap) == 0 and len(dev_test_overlap) == 0:
    print("NO LEAKAGE - Splits are clean!")
else:
    print("LEAKAGE DETECTED - Fix your split files!")

# Check label distribution
print(f"\nLabel distribution:")
print(f"  Train: \n{train_df['label'].value_counts()}")
print(f"  Dev: \n{dev_df['label'].value_counts()}")
print(f"  Test: \n{test_df['label'].value_counts()}")

# Check class balance
train_balance = train_df['label'].value_counts(normalize=True)
dev_balance = dev_df['label'].value_counts(normalize=True)
test_balance = test_df['label'].value_counts(normalize=True)

print(f"\nClass balance (Depression %):")
print(f"  Train: {train_balance.get(1, 0)*100:.1f}%")
print(f"  Dev:   {dev_balance.get(1, 0)*100:.1f}%")
print(f"  Test:  {test_balance.get(1, 0)*100:.1f}%")

# ============================================================
# STEP 4: SAVE FILES
# ============================================================
print("\n[4/4] Saving files...")

train_df.to_csv(TRAIN_OUTPUT, index=False)
dev_df.to_csv(DEV_OUTPUT, index=False)
test_df.to_csv(TEST_OUTPUT, index=False)

print(f"Saved: {TRAIN_OUTPUT}")
print(f"Saved: {DEV_OUTPUT}")
print(f"Saved: {TEST_OUTPUT}")

# Display sample of final data

print("SAMPLE OF FINAL TRAIN.CSV")

print(train_df.head(3))


print("DATASET CREATION COMPLETE!")

print(f"\nFinal statistics:")
print(f"Total samples: {len(train_df) + len(dev_df) + len(test_df)}")
print(f"Train: {len(train_df)} ({len(train_df)/(len(train_df)+len(dev_df)+len(test_df))*100:.1f}%)")
print(f"Dev:   {len(dev_df)} ({len(dev_df)/(len(train_df)+len(dev_df)+len(test_df))*100:.1f}%)")
print(f"Test:  {len(test_df)} ({len(test_df)/(len(train_df)+len(dev_df)+len(test_df))*100:.1f}%)")
    

