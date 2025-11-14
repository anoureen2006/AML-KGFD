import json
import numpy as np
import torch
import argparse
from tqdm import tqdm
from pathlib import Path

# NOTE: Assuming llama_cpp is correctly installed and accessible
try:
    from llama_cpp import Llama
except ImportError:
    print("⚠️ Warning: llama-cpp-python not found. This script requires it.")
    Llama = None


# --- Configuration ---
# MODEL_PATH is redundant if the path is provided in the Llama constructor,
# but we keep it here for clarity on expected model location.
MODEL_PATH = "models/llama3.Q4_K_M.gguf"
EMB_DIM = 4096 # Llama 3 embedding dimension

# --- Argument Parsing ---
def parse_args():
    p = argparse.ArgumentParser(description="Compute Llama-3 embeddings for news text data.")
    p.add_argument("--dataset", required=True, choices=["buzzfeed", "politifact"],
                   help="Dataset source to process: 'buzzfeed' or 'politifact'.")
    p.add_argument("--model-path", type=str, default="model/Meta-Llama-3-8B-Instruct-Q4_K_M.gguf",
                   help="Path to the GGUF model file.")
    p.add_argument("--gpu-layers", type=int, default=18,
                   help="Number of GPU layers for M1/M2/M3 acceleration.")
    return p.parse_args()

args = parse_args()

# --- Dynamic File Path Setup ---
# Input and output paths are now dynamically generated based on the dataset argument.
DATA_ROOT = Path("data") / args.dataset
DATA_ROOT.mkdir(parents=True, exist_ok=True) # Ensure the output directory exists

NEWS_JSON = DATA_ROOT / "news_text.json"
OUT_NPY = DATA_ROOT / "news_text_llama.npy"

EMBEDDINGS_PATH = OUT_NPY
# --- End Dynamic Path Setup ---

if Llama is None:
    print("🛑 Cannot proceed without llama_cpp. Please install it.")
    exit()

print(f"🚀 Loading LLAMA-3 embedding model for dataset: {args.dataset.upper()}...")

llm = Llama(
    model_path=args.model_path,
    embedding=True,
    n_gpu_layers=args.gpu_layers,
)

if not NEWS_JSON.exists():
    print(f"🛑 Input file not found: {NEWS_JSON}. Did you run preprocess_dbpedia_modified.py first?")
    exit()
    
with open(NEWS_JSON, "r", encoding="utf-8") as f:
    news_data = json.load(f)

ids = list(news_data.keys())
texts = [news_data[k] for k in ids]

embeds = []
for t in tqdm(texts, desc="Embedding Text"):
    # 1. Get the raw Llama output (shape: [num_tokens, EMB_DIM])
    # Note: llama_cpp.Llama.embed() for sequence input often returns 
    # the pooled result (1D) or the sequence (2D) depending on its internal settings.
    # The original logic handles this by checking dimensionality.
    e_raw = llm.embed(t)
    e_np = np.array(e_raw, dtype=np.float32)

    # 2. Check dimensionality and perform mean pooling if necessary
    e_pooled = None
    if e_np.ndim == 2 and e_np.shape[1] == EMB_DIM:
        # Standard case: sequence output. Perform mean pooling over the token dimension (axis=0).
        e_pooled = e_np.mean(axis=0)
    elif e_np.ndim == 1 and e_np.shape[0] == EMB_DIM:
        # Case where pooling might have been automatic (1D result is the embedding)
        e_pooled = e_np
    else:
        # Handles empty strings or malformed output by using a zero vector
        e_pooled = np.zeros(EMB_DIM, dtype=np.float32)
        # Note: We replaced the error print with a message on the current line for cleaner output with tqdm
        tqdm.write(f"⚠️ Warning: Non-standard embedding shape {e_np.shape} for a news item. Using zero vector.")
        
    embeds.append(e_pooled)


# --- Final Robust Array Conversion ---

# Step 1: Initialize a zero matrix of the correct final size
final_embeds = np.zeros((len(embeds), EMB_DIM), dtype=np.float32)

# Step 2: Iterate through the list of 1D embeddings (e_pooled) and copy
# This step primarily handles potential errors where the pooled vector was not exactly EMB_DIM.
for i, e in enumerate(embeds):
    e_np = np.array(e, dtype=np.float32)
    # Only copy if the dimension is correct (should be correct due to pooling/zero-fill above)
    if e_np.shape[0] == EMB_DIM:
        final_embeds[i, :] = e_np

# --- End Fixed Block ---

# Save the embeddings file
np.save(EMBEDDINGS_PATH, final_embeds)
print(f"✅ Saved Llama embeddings of shape {final_embeds.shape} to {EMBEDDINGS_PATH}")