#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import json
import pandas as pd

IN_JSON = "/nfs/home/jtan/experiment2/text_segments_llama.json"
OUT_CSV = "/nfs/home/jtan/experiment2/segments_llama.csv"

with open(IN_JSON) as f:
    data = json.load(f)

df = pd.DataFrame(data)
df.to_csv(OUT_CSV, index=False)

print("Done! Saved CSV:", OUT_CSV)
print(df.head())

