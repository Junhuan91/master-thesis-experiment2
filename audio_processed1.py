#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import pandas as pd
from pydub import AudioSegment

base_dir = "/nfs/scratch/dmamontov/daicwoz"
output_dir = "/nfs/home/jtan/project_mental"
audio_dir = os.path.join(output_dir, "AUDIO")
preprocessed_audio_dir = os.path.join(output_dir,"preprocessed_audio")

os.makedirs(audio_dir,exist_ok=True)
os.makedirs(preprocessed_audio_dir,exist_ok=True)

print(f"base_dir:{base_dir}")
print(f"output_dir:{output_dir}")
print("="*60)

if not os.path.exists(base_dir):
    print(f"ERROR: Base directory doesn't exist:{base_dir}")
    exit(1)
    
def process_audio():
    processed = 0
    skipped = 0
    
    for i in range(300,493):
        if i in [342,394,398,460]:
            continue
        
        folder = os.path.join(base_dir, f"{i}_P")
        transcript_file = os.path.join(folder,f"{i}_TRANSCRIPT.csv")
        audio_file = os.path.join(folder,f"{i}_AUDIO.wav")
        
        try:
            df = pd.read_csv(transcript_file,sep='\t')
            participant_data = df[df['speaker'] == 'Participant']
            
            if len(participant_data) == 0:
                print(f"{i}:No participant data")
                skipped += 1
                continue
            
            audio = AudioSegment.from_wav(audio_file)
            n = 1
            
            for index, row in participant_data.iterrows():
                start_time = row['start_time']*1000
                stop_time = row['stop_time']*1000
                segment = audio[start_time:stop_time]
                segment_filename = os.path.join(audio_dir, f"{i}_{n}.wav")
                segment.export(segment_filename,format="wav")
                n += 1
            print(f"{i}:{n-1} segments")
            processed += 1
        
        
        except Exception as e:
            print(f"{i}:{e}")
            skipped += 1
        
        
    print(f"\n{processed} processed, {skipped} skipped")
    return processed

def combine_audio():
    combined = 0 
    for i in range(300,493):
        if i in [342,394,398,460]:
            continue
            
        participant_audio_files = []
        
        for n in range(1,1000):
            segment_filename = os.path.join(audio_dir, f"{i}_{n}.wav")
            if os.path.exists(segment_filename):
                participant_audio_files.append(segment_filename)
            else:
                break
                
        if len(participant_audio_files) == 0:
            continue
            
        for j in range(0, len(participant_audio_files),5):
            audio_segments = []
            for k in range(j, min(j+5,len(participant_audio_files))):
                audio_segments.append(AudioSegment.from_wav(participant_audio_files[k]))
                
            combined_audio = sum(audio_segments)
            combined_audio_filename = os.path.join(preprocessed_audio_dir, f"{i}_{(j//5)+1}.wav")
            combined_audio.export(combined_audio_filename,format="wav")
            combined += 1
            
            for file_path in participant_audio_files[j:j+5]:
                os.remove(file_path)
    print(f"{combined} files combined")
    return combined

def main():
    print("step1: wxtract segments")
    processed = process_audio()
    
    if processed == 0:
        print("No participants processed!")
        return
    
    print("step2:combine segments")
    combined = combine_audio()
    
    if combined == 0:
        print("No files combined!")
        return
    print(f"Done>! {combined} files in {preprocessed_audio_dir}")
    
if __name__== "__main__":
    main()
                        
            
                
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
    

