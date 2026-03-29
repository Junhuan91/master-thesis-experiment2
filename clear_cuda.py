#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#!/usr/bin/env python
"""
Clear CUDA Memory
Run this to free up GPU memory before training
"""

import torch
import gc

print("="*60)
print("CLEARING CUDA MEMORY")
print("="*60)
print()

# Check CUDA
if not torch.cuda.is_available():
    print("❌ CUDA not available")
    exit(0)

# Before clearing
print("BEFORE CLEARING:")
print(f"  Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
print(f"  Reserved:  {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")
print()

# Clear cache
print("Clearing cache...")
torch.cuda.empty_cache()
gc.collect()

# After clearing
print("\nAFTER CLEARING:")
print(f"  Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
print(f"  Reserved:  {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")
print()

# Show GPU info
print("GPU INFO:")
print(f"  Device: {torch.cuda.get_device_name(0)}")
print(f"  Total Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
print()

print("="*60)
print("✅ Memory cleared!")
print("="*60)

