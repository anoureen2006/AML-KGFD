# FILE: precompute_images.py (FINAL, ALIGNED, CLEANED)

from __future__ import annotations
from typing import List, Optional
import os, json, argparse
import numpy as np
from tqdm import tqdm
from PIL import Image
import requests
import torch
from pathlib import Path

from transformers import CLIPModel, CLIPProcessor
import hashlib
from io import BytesIO


def download_image(url: str, cache_dir: Path) -> str | None:
    """
    Downloads an image from a URL and saves it in cache_dir.
    Uses MD5 hash of the URL as filename to avoid invalid characters.
    
    Returns the local file path, or None if download failed.
    """
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
    
    # Create a safe filename using MD5 hash
    file_ext = os.path.splitext(url)[-1].split("?")[0]  # keep extension if present
    if file_ext.lower() not in [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"]:
        file_ext = ".jpg"  # default extension
    
    filename = hashlib.md5(url.encode()).hexdigest() + file_ext
    file_path = os.path.join(cache_dir, filename)
    
    # Skip if already downloaded
    if os.path.exists(file_path):
        return file_path
    
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()  # raise exception for HTTP errors
        with open(file_path, "wb") as f:
            f.write(response.content)
        try:
            with Image.open(file_path) as img:
                img.verify()  # check integrity
            return file_path
        except Exception:
            # We use tqdm.write to print without disrupting the progress bar
            tqdm.write(f"⚠️ Broken image skipped: {file_path}")
            os.remove(file_path)
            return None
        
    except Exception as e:
        tqdm.write(f"❌ Failed to download {url}: {e}")
        return None


def build_clip(device):
    print("\n🔗 Loading CLIP ViT-L/14...")
    model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    print("✅ Loaded CLIP ViT-L/14 (feature dim = 768)\n")
    return model, processor


def safe_load_image(path):
    try:
        img = Image.open(path)
        img = img.convert("RGB")
        if img.size[0] < 10 or img.size[1] < 10:
            img = img.resize((64, 64))
        return img
    except:
        return None


@torch.inference_mode()
def embed(model, processor, device, paths, batch=16):
    feats = []
    for i in range(0, len(paths), batch):
        subset = paths[i:i+batch]
        imgs = [safe_load_image(p) if p is not None else None for p in subset]
        valid = [img for img in imgs if img is not None]

        if len(valid) == 0:
            feats += [None] * len(subset)
            continue

        pixel = processor(images=valid, return_tensors="pt")["pixel_values"].to(device)
        out = model.get_image_features(pixel).cpu().numpy()

        k = 0
        for img in imgs:
            if img is None:
                feats.append(None)
            else:
                feats.append(out[k])
                k += 1
    return feats


def parse():
    p = argparse.ArgumentParser(description="Compute CLIP embeddings for news images.")
    p.add_argument("--dataset", required=True, choices=["buzzfeed", "politifact"],
                   help="Dataset source to process: 'buzzfeed' or 'politifact'.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="Device to use for CLIP model (e.g., 'cuda:0', 'cpu').")
    p.add_argument("--batch-size", type=int, default=16)
    return p.parse_args()


if __name__ == "__main__":
    args = parse()
    device = torch.device(args.device)
    
    # --- Dynamic Path Setup ---
    DATA_ROOT = Path("data") / args.dataset
    DATA_ROOT.mkdir(parents=True, exist_ok=True) # Ensure the output directory exists
    
    NEWS_IDS_PATH = DATA_ROOT / "news_ids.json"
    IMAGE_JSON_PATH = DATA_ROOT / "news_images.json"
    OUTPUT_NPY_PATH = DATA_ROOT / "news_images_clip.npy"
    CACHE_DIR = DATA_ROOT / "image_cache"
    
    # Check for required input files
    if not NEWS_IDS_PATH.exists():
        raise FileNotFoundError(f"Missing news IDs JSON: {NEWS_IDS_PATH}. Run preprocessing first.")
    if not IMAGE_JSON_PATH.exists():
        raise FileNotFoundError(f"Missing clean image list JSON: {IMAGE_JSON_PATH}. Run preprocessing first.")
    # --- End Dynamic Path Setup ---


    # Load ordered list of news IDs
    news_ids = json.load(open(NEWS_IDS_PATH))

    # Load the clean ordered image URL list
    try:
        clean_images_list_of_lists = json.load(open(IMAGE_JSON_PATH))
    except FileNotFoundError:
        # This is caught by the check above, but kept for redundancy
        raise FileNotFoundError(f"Missing clean image list JSON: {IMAGE_JSON_PATH}. Run preprocess_dbpedia.py first.")

    # Enforce strict alignment
    if len(clean_images_list_of_lists) != len(news_ids):
        raise ValueError(
            f"{IMAGE_JSON_PATH.name} length ({len(clean_images_list_of_lists)}) does not match {NEWS_IDS_PATH.name} length ({len(news_ids)})."
        )

    # --- MODIFIED URL EXTRACTION BLOCK (Cleaned) ---
    urls_in_order = []
    for urls in clean_images_list_of_lists:
        url = None
        if isinstance(urls, list) and len(urls) > 0:
            # Case 1: Correct format (list of strings)
            url = urls[0]
        elif isinstance(urls, str):
            # Case 2: Corrupted format (string representation of a list)
            try:
                # Safely evaluate the string to get the actual list
                temp_list = json.loads(urls.replace("'", '"')) 
                if isinstance(temp_list, list) and len(temp_list) > 0:
                    url = temp_list[0]
            except (json.JSONDecodeError, AttributeError):
                # Fallback: simple string cleaning (removes leading/trailing quotes/brackets)
                url = urls.strip().strip("[]").strip("'\"")
                # Basic check to see if it still looks like a URL
                if not url.startswith("http"):
                    url = None 
        
        urls_in_order.append(url)
    # --- END MODIFIED URL EXTRACTION BLOCK ---


    os.makedirs(CACHE_DIR, exist_ok=True)

    print(f"\n📦 Downloading Images for {args.dataset.upper()} to {CACHE_DIR}...")
    paths = []
    
    progress = tqdm(enumerate(news_ids), total=len(news_ids))
    for i, nid in progress:
        
        url = urls_in_order[i]
        url=url.strip().strip("['").strip("']") if isinstance(url, str) else None
        
        
        # Pass the Path object to the download function
        p = download_image(url, CACHE_DIR) if isinstance(url, str) else None
        
        paths.append(p)
        
        if p is None:
            progress.set_postfix({"status": "❌ no image"}, refresh=False)
        else:
            progress.set_postfix({"status": "✅ saved"}, refresh=False)

    print("\n🎨 Extracting CLIP Features...")
    model, processor = build_clip(device)
    print("Checking cache integrity...")
    real = [p for p in paths if p is not None and os.path.exists(p) and os.path.getsize(p) > 1024]
    print(f"Valid images in cache: {len(real)} / {len(paths)}")

    raw = embed(model, processor, device, paths, args.batch_size)

    print("\n🧩 Aligning final matrix...")
    FEATURE_DIM = 768 # CLIP ViT-L/14 feature dimension
    final = []
    for x in raw:
        if x is None:
            final.append(np.zeros(FEATURE_DIM, dtype=np.float32))
        else:
            final.append(x.astype(np.float32))

    final = np.vstack(final)
    np.save(OUTPUT_NPY_PATH, final)

    print(f"\n💾 Saved {OUTPUT_NPY_PATH} with shape {final.shape}\n✅ Done.\n")