#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import pandas as pd
import csv
import numpy as np

base_dir = '/nfs/scratch/dmamontov/daicwoz'
output_dir = '/nfs/home/jtan/experiment2'
excluded_folders = ['342','394','398','460']
folder_range = range(300,493)
folders_to_process = [str(folder_id) for folder_id in folder_range if str(folder_id) not in excluded_folders]

# Initialize the output dataframe
output_data = []

for folder_id in folders_to_process:
    folder_path = os.path.join(base_dir,f"{folder_id}_P")
    
    if not os.path.exists(folder_path):
        continue
    
    transcript_file = os.path.join(folder_path,f"{folder_id}_TRANSCRIPT.csv")
    
    if not os.path.exists(transcript_file):
        print(f"Transcript not found:{transcript_file}")
        continue
        
        
    try:
        transcript_df = pd.read_csv(transcript_file,sep='\t',quoting=csv.QUOTE_NONE,encoding='utf-8')
        participant_values = transcript_df[transcript_df['speaker']=='Participant']['value'].tolist()
        participant_values = [str(val) if not pd.isna(val) else "" for val in participant_values]
        
        participant_values = [val + "." if not val.endswith((".","?","!")) else val for val in participant_values]
        
        paragraphs = []
        for i in range(0,len(participant_values),5):
            paragraph = "".join(participant_values[i:i+5])
            if paragraph:
                paragraphs.append(paragraph)
                
        for paragraph in paragraphs:
            output_data.append({'id':folder_id,
                               'index':paragraph
                               })
    except Exception as e: 
        print(f"Error processing folder {folder_id}:{e}")
        
output_df = pd.DataFrame(output_data)
output_file = os.path.join(output_dir, "processed_transcript.csv")
output_df.to_csv(output_file,index=False)

print(f"Processing complete. Output saved to {output_file}")
print(f"Total rows: {len(output_df)}")

        

