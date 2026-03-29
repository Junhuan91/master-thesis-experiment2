#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from dotenv import load_dotenv
import os

load_dotenv("/nfs/home/jtan/experiment2/.env")

print(os.getenv("DEEPSEEK_API_KEY"))

