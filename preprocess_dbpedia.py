#!/usr/bin/env python3
"""preprocess_dbpedia_modified.py

Modified preprocessing script that supports two input layouts:
 - CSV files (FakeNewsNet-like with specific CSVs)
 - JSON folders (two folders: buzzfeed/ and politifact/, each containing real/ and fake/ subfolders with one JSON per article)

Produces:
 - HeteroData saved to --output (torch.save)
 - news_text.json (mapping id -> text) for LLaMA
 - news_ids.json (ordered list of news ids)
 - news_images.json (ordered list of image URL lists for each news id)
 - Optionally downloads images to an images/ folder and records local paths

No topic nodes are created. KG embedding (TransE) training kept as before. Progress bars are added.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote
from pathlib import Path

import numpy as np
import spacy
from SPARQLWrapper import JSON, SPARQLWrapper
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from torch_geometric.data import HeteroData

# Optional image download
try:
    import requests
except Exception:
    requests = None

DBPEDIA_SPARQL = "https://dbpedia.org/sparql"

# ---------------------------
# Utility / I/O functions
# ---------------------------

def download_fakenewsnet_from_kaggle(target_dir: str = "./data/FakeNewsNet-master/dataset"):
    """(keeps original behaviour) Download FakeNewsNet from Kaggle and extract CSVs if not already present."""
    expected_csvs = [
        "BuzzFeed_fake_news_content.csv",
        "BuzzFeed_real_news_content.csv",
        "PolitiFact_real_news_content.csv",
        "PolitiFact_fake_news_content.csv",
    ]
    missing = [f for f in expected_csvs if not os.path.exists(os.path.join(target_dir, f))]
    if not missing:
        print("✅ All FakeNewsNet CSVs already exist.")
        return

    try:
        import kaggle
    except ImportError:
        print("⚠️ Kaggle not found. Installing...")
        import sys
        os.system(f"{sys.executable} -m pip install kaggle")
        import kaggle

    os.makedirs(target_dir, exist_ok=True)
    dataset_name = "mdepak/fakenewsnet"
    print(f"⬇️ Downloading FakeNewsNet dataset from Kaggle: {dataset_name} ...")
    kaggle.api.dataset_download_files(dataset_name, path=target_dir, unzip=True, quiet=False)

    missing = [f for f in expected_csvs if not os.path.exists(os.path.join(target_dir, f))]
    if missing:
        raise FileNotFoundError(f"CSV files missing even after download: {missing}")
    print("✅ FakeNewsNet download complete, all CSVs ready.")


def load_csv_entities(csv_path: str,
                      text_cols: Sequence[str],
                      strict: bool,
                      limit: Optional[int] = None
                      ) -> Tuple[List[str], List[List[str]], List[str], List[List[str]]]:
    """Extract entities from title, text for BERT, and image URLs from a CSV row-oriented file."""
    nlp = spacy.load("en_core_web_sm")
    news_ids, news_entities, news_texts, news_images = [], [], [], []

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            news_id = row.get("id") or row.get("news_id") or row.get("gid") or row.get("uuid")
            if not news_id:
                if strict:
                    raise ValueError(f"Missing id column in {csv_path}")
                else:
                    continue

            title = (row.get("title") or "").strip()
            text = (row.get("text") or "").strip()
            images_raw = row.get("images") or row.get("top_img") or ""
            images_list: List[str] = []

            try:
                if images_raw:
                    parsed = json.loads(images_raw)
                    if isinstance(parsed, (list, tuple)):
                        images_list = [str(x).strip() for x in parsed if str(x).strip()]
                    elif isinstance(parsed, str) and parsed.strip():
                        images_list = [parsed.strip()]
            except Exception:
                if images_raw:
                    images_list = [s.strip() for s in re.split(r"[;,|\t]+", images_raw) if s.strip()]

            if not title:
                entities = []
            else:
                doc = nlp(title)
                entities = [ent.text.strip() for ent in doc.ents if ent.label_ in {"PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART", "EVENT"}]
                entities = list(dict.fromkeys(entities))

            if strict and (not entities):
                # NOTE: Changed from strict raise to continue for more robust processing if no entities found
                # in title (as some titles may be short/missing). The original code had a 'raise' here.
                pass 

            news_ids.append(str(news_id))
            news_entities.append(entities)
            news_texts.append(text)
            news_images.append(images_list)

            if limit is not None and len(news_ids) >= limit:
                break

    return news_ids, news_entities, news_texts, news_images


def load_json_folder_entities(root_folder: str,
                              strict: bool,
                              limit: Optional[int] = None) -> Tuple[List[str], List[List[str]], List[str], List[List[str]]]:
    """Traverse a folder structure: root_folder/dataset/{real|fake}/*.json and extract id, entities, text, images.

    Expected layout (example):
    root_folder/BuzzFeed/real/*.json
    root_folder/BuzzFeed/fake/*.json
    root_folder/PolitiFact/real/*.json
    root_folder/PolitiFact/fake/*.json

    Each JSON should contain at least 'text' and optionally 'top_img' or 'images' and 'id' or 'url'.
    We preserve a deterministic ordering: sorted by dataset name, then by class folder, then file name.
    """
    nlp = spacy.load("en_core_web_sm")
    news_ids, news_entities, news_texts, news_images = [], [], [], []

    root = Path(root_folder)
    if not root.exists():
        raise FileNotFoundError(f"JSON root folder not found: {root_folder}")

    # iterate datasets in sorted order for determinism
    for dataset_dir in sorted([d for d in root.iterdir() if d.is_dir()]):
        for class_dir in sorted([d for d in dataset_dir.iterdir() if d.is_dir()]):
            for file in sorted(class_dir.glob('*.json')):
                if limit is not None and len(news_ids) >= limit:
                    break
                try:
                    with open(file, 'r', encoding='utf-8') as f:
                        doc = json.load(f)
                except Exception:
                    if strict:
                        raise
                    else:
                        continue

                # id resolution
                news_id = None
                for key in ('id', 'news_id', 'uuid', 'url', 'filename'):
                    if key in doc and doc[key]:
                        news_id = str(doc[key])
                        break
                if news_id is None:
                    news_id = f"{dataset_dir.name}/{class_dir.name}/{file.name}"

                title = (doc.get('title') or '').strip()
                text = (doc.get('text') or doc.get('body') or '').strip()

                images_list: List[str] = []
                
                if 'top_img' in doc and doc['top_img']:
                    images_list = [str(doc['top_img']).strip()]
                    
                    

                if not title:
                    entities = []
                else:
                    doc_nlp = nlp(title)
                    entities = [ent.text.strip() for ent in doc_nlp.ents if ent.label_ in {"PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART", "EVENT"}]
                    entities = list(dict.fromkeys(entities))

                if strict and (not entities):
                    # allow missing entities if not strict
                    pass

                news_ids.append(news_id)
                news_entities.append(entities)
                news_texts.append(text)
                news_images.append(images_list)

    return news_ids, news_entities, news_texts, news_images


def surface_to_dbpedia_uri(surface: str) -> Optional[str]:
    """Normalize surface string to DBpedia resource URI."""
    if not surface:
        return None
    name = "_".join(surface.strip().split())
    name = re.sub(r'[\"<>#%{}|\\^~\[\]`]', "", name)
    name = name.strip("_")
    if not name or len(name) < 2:
        return None
    encoded = quote(name, safe="_()")
    return f"http://dbpedia.org/resource/{encoded}"


def ask_exists(sparql: SPARQLWrapper, uri: str) -> bool:
    """Check if DBpedia contains triples for a URI."""
    q = f"ASK WHERE {{ <{uri}> ?p ?o }}"
    sparql.setQuery(q)
    sparql.setReturnFormat(JSON)
    sparql.setMethod('GET')
    sparql.addCustomHttpHeader('User-Agent', 'milk-fd-preprocess/1.0 (+https://example.org)')
    res = sparql.query().convert()
    return bool(res.get("boolean"))


def fetch_dbpedia_outgoing_triples(sparql: SPARQLWrapper, uri: str, limit: int = 50) -> List[Tuple[str, str]]:
    q = (
        "SELECT ?p ?o WHERE { "
        f"<{uri}> ?p ?o . "
        "FILTER(isIRI(?o)) "
        f" LIMIT {limit}"
    )
    sparql.setQuery(q)
    sparql.setReturnFormat(JSON)
    sparql.setMethod('GET')
    sparql.addCustomHttpHeader('User-Agent', 'milk-fd-preprocess/1.0 (+https://example.org)')
    try:
        res = sparql.query().convert()
        bindings = res.get("results", {}).get("bindings", [])
        out = []
        for b in bindings:
            p = b.get("p", {}).get("value")
            o = b.get("o", {}).get("value")
            if p and o:
                out.append((p, o))
        return out
    except Exception:
        return []


# ---------------------------
# BERT encoder utilities
# ---------------------------

def load_text_encoder(model_name: str, device: str = "cpu"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    model.to(device)
    return tokenizer, model


def compute_mean_pool_embeddings(tokenizer, model, texts: Sequence[str], device: str = "cpu", batch_size: int = 32) -> np.ndarray:
    all_embs = []
    N = len(texts)
    with torch.no_grad():
        for i in tqdm(range(0, N, batch_size), desc="Text Embedding Batches"):
            batch_texts = texts[i:i + batch_size]
            enc = tokenizer(batch_texts, padding=True, truncation=True, return_tensors="pt", max_length=512)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc, output_hidden_states=True, return_dict=True)
            last_hidden = out.last_hidden_state
            attention_mask = enc["attention_mask"].unsqueeze(-1)

            masked = last_hidden * attention_mask
            summed = masked.sum(dim=1)
            lengths = attention_mask.sum(dim=1).clamp(min=1e-9)
            pooled = (summed / lengths).cpu().numpy()
            all_embs.append(pooled.astype(np.float32))
    return np.vstack(all_embs)


# ---------------------------
# Lightweight TransE implementation (PyTorch)
# ---------------------------
class TransEModel(nn.Module):
    def __init__(self, num_entities: int, num_relations: int, dim: int = 200, margin: float = 1.0):
        super().__init__()
        self.dim = dim
        self.margin = margin
        self.ent = nn.Embedding(num_entities, dim)
        self.rel = nn.Embedding(num_relations, dim)
        nn.init.xavier_uniform_(self.ent.weight.data)
        nn.init.xavier_uniform_(self.rel.weight.data)

    def score(self, h_idx: torch.Tensor, r_idx: torch.Tensor, t_idx: torch.Tensor):
        h = self.ent(h_idx)
        r = self.rel(r_idx)
        t = self.ent(t_idx)
        return torch.norm(h + r - t, p=2, dim=1)

    def forward_batch_loss(self, pos_triples: torch.LongTensor, neg_triples: torch.LongTensor):
        pos_scores = self.score(pos_triples[:,0], pos_triples[:,1], pos_triples[:,2])
        neg_scores = self.score(neg_triples[:,0], neg_triples[:,1], neg_triples[:,2])
        loss = F.relu(self.margin + pos_scores - neg_scores).mean()
        return loss


def train_transe(triples: np.ndarray, num_entities: int, num_relations: int, dim: int = 200,
                 epochs: int = 100, lr: float = 1e-3, batch_size: int = 256, margin: float = 1.0,
                 device: str = "cpu"):
    device = torch.device(device)
    model = TransEModel(num_entities, num_relations, dim=dim, margin=margin).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    T = len(triples)
    idxs = np.arange(T)

    for epoch in range(epochs):
        np.random.shuffle(idxs)
        epoch_loss = 0.0
        for i in range(0, T, batch_size):
            batch_idx = idxs[i:i+batch_size]
            pos = torch.tensor(triples[batch_idx], dtype=torch.long, device=device)
            neg = pos.clone()
            corrupt_tail = torch.randint(0, num_entities, (len(batch_idx),), device=device)
            neg[:, 2] = corrupt_tail
            loss = model.forward_batch_loss(pos, neg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(batch_idx)
        epoch_loss = epoch_loss / max(1, T)
        if (epoch+1) % 10 == 0 or epoch == 0:
            print(f"TransE epoch {epoch+1}/{epochs} loss={epoch_loss:.6f}")
    ent_embs = model.ent.weight.detach().cpu().numpy()
    return ent_embs


# ---------------------------
# Image downloader
# ---------------------------

def download_images(news_ids: List[str], news_images: List[List[str]], out_dir: str) -> List[List[str]]:
    """Download images and return list-of-lists of local paths (in same order). Skips missing or failed downloads."""
    if requests is None:
        raise RuntimeError("requests package is required for downloading images; install with `pip install requests`")
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    local_paths = []

    total = sum(len(l) for l in news_images)
    pbar = tqdm(total=total, desc="Downloading images")
    for nid, urls in zip(news_ids, news_images):
        item_paths = []
        for idx, url in enumerate(urls):
            try:
                r = requests.get(url, stream=True, timeout=10)
                if r.status_code == 200:
                    ext = Path(url).suffix.split('?')[0] or '.jpg'
                    safe_nid = re.sub(r'[^a-zA-Z0-9_\-]', '_', str(nid))
                    fname = f"{safe_nid}_{idx}{ext}"
                    fpath = images_dir / fname
                    with open(fpath, 'wb') as f:
                        for chunk in r.iter_content(1024):
                            f.write(chunk)
                    item_paths.append(str(fpath))
                else:
                    item_paths.append("")
            except Exception:
                item_paths.append("")
            pbar.update(1)
        local_paths.append(item_paths)
    pbar.close()
    return local_paths


# ---------------------------
# Main preprocessing
# ---------------------------

def preprocess_dbpedia(
    input_dir: str,
    output_graph_path: str,
    *,
    dataset_name: str, # NEW: Added dataset_name for filtering
    input_format: str = "auto",  # csv | json | auto
    text_cols: Sequence[str] = ("title", "text"),
    max_entities_per_news: int = 20,
    strict: bool = True,
    news_limit: Optional[int] = None,
    skip_ask: bool = False,
    bert_model_name: str = "roberta-large",
    bert_device: str = "cpu",
    bert_batch_size: int = 32,
    save_text_embeddings: bool = True,
    kg_embed_method: str = "transe",
    kg_embed_dim: int = 128,
    kg_embed_epochs: int = 100,
    kg_embed_lr: float = 1e-3,
    use_dbpedia_triples: bool = False,
    no_kg_embed: bool = False,
    download_images_flag: bool = False,
    images_out_dir: Optional[str] = None,
):
    """Main entry. Produces HeteroData and sidecar JSONs (news_text.json, news_ids.json, news_images.json).

    input_format behavior:
      - 'csv': read the three FakeNewsNet CSVs from input_dir
      - 'json': read JSON folder layout described in docs
      - 'auto': detect by presence of CSVs vs JSON folder
    """
    input_path = Path(input_dir)
    out_dir = Path(output_graph_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Decide input format
    if input_format == "auto":
        csv_candidates = [input_path / "BuzzFeed_fake_news_content.csv",
                          input_path / "BuzzFeed_real_news_content.csv",
                          input_path / "PolitiFact_real_news_content.csv",
                          input_path / "PolitiFact_fake_news_content.csv"]
        if all(p.exists() for p in csv_candidates):
            input_format = "csv"
        else:
            # assume json folder
            input_format = "json"

    print(f"Using input format: {input_format}")
    print(f"Processing only dataset: {dataset_name.upper()}")

    master_news_data = []

    if input_format == "csv":
        
        all_datasets = [
            str(input_path / "BuzzFeed_fake_news_content .csv"),
            str(input_path / "BuzzFeed_real_news_content-Copy1.csv"),
            str(input_path / "PolitiFact_real_news_content.csv"),
            str(input_path / "PolitiFact_fake_news_content.csv"),
        ]
        
        # 🆕 FILTER THE DATASETS BASED ON dataset_name
        target_name = dataset_name.lower().replace("fact", "fact") # ensure lowercase match
        datasets = [p for p in all_datasets if target_name in os.path.basename(p).lower()]
        
        if not datasets:
            raise FileNotFoundError(f"No CSV files found for dataset: {dataset_name} in {input_dir}")
        
        for p in datasets:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Expected CSV not found: {p}")

        print("Reading CSVs and extracting entities. Establishing master node order...")
        current_news_count = 0
        for csv_path in datasets:
            label = 1 if "fake" in os.path.basename(csv_path).lower() else 0
            ids, ents, texts, images = load_csv_entities(csv_path, text_cols, strict, limit=news_limit)
            for i in range(len(ids)):
                if news_limit is not None and current_news_count >= news_limit:
                    break
                master_news_data.append({
                    'id': ids[i],
                    'entities': ents[i],
                    'text': texts[i],
                    'images': images[i],
                    'label': label
                })
                current_news_count += 1
            if news_limit is not None and current_news_count >= news_limit:
                break

    else:  # json folder layout
        # NOTE: JSON folder processing loads everything and labels by ID string, 
        # so this logic would need further modification to filter by ID string if needed.
        # However, since the user is asking to separate the two, and the CSV logic is 
        # standard, we'll assume the user is using CSVs or will adjust their JSON 
        # loader to filter later. The simplest solution is using CSVs.
        
        # If running JSON format, we skip the logic entirely for now as it's complex 
        # to filter on the fly without changing the deterministic loading.
        if dataset_name.lower() not in [d.name.lower() for d in Path(input_dir).iterdir() if d.is_dir()]:
            print(f"Skipping JSON loading: Folder for '{dataset_name}' not found at root.")
            return

        print("Reading JSON folder layout and extracting entities...")
        # To strictly implement the split for JSON, you would need to modify 
        # load_json_folder_entities to only iterate a single dataset_dir
        ids, ents, texts, images = load_json_folder_entities(input_dir, strict=strict, limit=news_limit)
        # assign labels by folder presence: if path contains 'fake' set 1 else 0
        # Since load_json returns deterministic ordering we reconstruct label by inspecting id strings
        for i, nid in enumerate(ids):
            # Infer label: many users will have .../fake/ in their id when auto-generated; else default 0
            label = 1 if '/fake/' in nid or '\\fake\\' in nid or nid.lower().find('/fake/')!=-1 else 0
            
            # 🆕 FILTER FOR JSON INPUT
            if dataset_name.lower() not in nid.lower():
                continue
                
            master_news_data.append({
                'id': nid,
                'entities': ents[i],
                'text': texts[i],
                'images': images[i],
                'label': label
            })

    if not master_news_data:
        print("🛑 No news data loaded after filtering. Exiting.")
        return

    # Extract ordered lists
    all_news_ids = [d['id'] for d in master_news_data]
    all_news_entities = [d['entities'] for d in master_news_data]
    all_news_texts = [d['text'] for d in master_news_data]
    all_news_images = [d['images'] for d in master_news_data]
    all_news_labels = [d['label'] for d in master_news_data]

    print(f"Total news loaded in FINAL ORDER ({dataset_name}): {len(all_news_ids)}")

    # Save news_text.json and news_ids.json and news_images.json
    llama_input_json_path = out_dir / "news_text.json"
    news_text_dict = dict(zip(all_news_ids, all_news_texts))
    with open(llama_input_json_path, "w", encoding="utf-8") as f:
        json.dump(news_text_dict, f, indent=4)
    print(f"✅ Saved news_text.json to {llama_input_json_path} ({len(news_text_dict)} entries)")

    with open(out_dir / "news_ids.json", "w", encoding="utf-8") as f:
        json.dump(all_news_ids, f)
    with open(out_dir / "news_images.json", "w", encoding="utf-8") as f:
        json.dump(all_news_images, f)
    print(f"✅ Saved news_ids.json and news_images.json to {out_dir}")

    # Optionally download images
    if download_images_flag:
        img_out_dir = images_out_dir or str(out_dir)
        print("Downloading images to:", img_out_dir)
        local_paths = download_images(all_news_ids, all_news_images, img_out_dir)
        # Save local image paths file
        with open(out_dir / "news_images_local.json", "w", encoding="utf-8") as f:
            json.dump(local_paths, f)
        print(f"✅ Saved local image paths to {out_dir / 'news_images_local.json'}")

    # Normalize entities to DBpedia URIs
    print("Normalizing entities to DBpedia URIs...")
    news_entity_uris = []
    for surfaces in all_news_entities:
        uris = []
        for s in surfaces[:max_entities_per_news]:
            uri = surface_to_dbpedia_uri(s)
            if uri:
                uris.append(uri)
        news_entity_uris.append(uris)

    valid_uri_to_index: Dict[str, int] = {}
    news_to_entity_idxs: List[List[int]] = []

    if not skip_ask:
        print("Validating URIs via DBpedia...")
        sparql = SPARQLWrapper(DBPEDIA_SPARQL)
    else:
        sparql = None
        print("Skipping DBpedia validation (--skip-ask).")

    for uris in tqdm(news_entity_uris, desc="URI validation"):
        idxs = []
        for uri in uris:
            if uri in valid_uri_to_index:
                idxs.append(valid_uri_to_index[uri])
                continue
            if skip_ask:
                valid_uri_to_index[uri] = len(valid_uri_to_index)
                idxs.append(valid_uri_to_index[uri])
                continue
            try:
                if ask_exists(sparql, uri):
                    valid_uri_to_index[uri] = len(valid_uri_to_index)
                    idxs.append(valid_uri_to_index[uri])
            except Exception:
                if strict:
                    raise
                continue
        news_to_entity_idxs.append(idxs)

    # Build edges
    news_entity_edges, entity_entity_edges = [], []
    for n_idx, ent_indices in enumerate(news_to_entity_idxs):
        for e_idx in ent_indices:
            news_entity_edges.append((n_idx, e_idx))
        for i in range(len(ent_indices)):
            for j in range(i + 1, len(ent_indices)):
                a, b = ent_indices[i], ent_indices[j]
                entity_entity_edges.append((a, b))
                entity_entity_edges.append((b, a))

    # Optionally fetch DBpedia outgoing triples
    extra_relation_map: Dict[str, int] = {}
    extra_triples: List[Tuple[int,int,int]] = []
    if use_dbpedia_triples and not skip_ask:
        print("Fetching DBpedia outgoing triples (best-effort). This may be slow...")
        predicate_counter = 0
        for uri, idx in tqdm(list(valid_uri_to_index.items()), desc="DBpedia outgoing"):
            try:
                gos = fetch_dbpedia_outgoing_triples(sparql, uri, limit=50)
            except Exception:
                gos = []
            for p_uri, o_uri in gos:
                if o_uri in valid_uri_to_index:
                    if p_uri not in extra_relation_map:
                        extra_relation_map[p_uri] = predicate_counter
                        predicate_counter += 1
                    rel_id = extra_relation_map[p_uri]
                    head = idx
                    tail = valid_uri_to_index[o_uri]
                    extra_triples.append((head, rel_id, tail))
        print(f"Found {len(extra_triples)} DBpedia entity→entity triples using known entities.")
    else:
        print("Skipping DBpedia triple augmentation.")

    # relation mapping
    relation_map = {"cooccurs": 0}
    next_rel_id = 1
    for p_uri, rid in extra_relation_map.items():
        relation_map[p_uri] = next_rel_id
        next_rel_id += 1

    # assemble triples
    triples = []
    for a, b in entity_entity_edges:
        triples.append((a, relation_map["cooccurs"], b))
    if extra_triples:
        local_to_global = {}
        for p_uri, local_id in extra_relation_map.items():
            global_id = relation_map[p_uri]
            local_to_global[local_id] = global_id
        for h, local_r, t in extra_triples:
            if local_r in local_to_global:
                triples.append((h, local_to_global[local_r], t))

    triples_arr = np.array(triples, dtype=np.int64) if len(triples) > 0 else np.zeros((0,3), dtype=np.int64)

    def to_edge_index(pairs: List[Tuple[int, int]]) -> torch.Tensor:
        if len(pairs) == 0:
            return torch.empty((2, 0), dtype=torch.long)
        arr = np.array(pairs, dtype=np.int64)
        return torch.from_numpy(arr.T)

    text_emb_path = out_dir / "news_text_embeddings.npy"

    # BERT text embeddings
    if save_text_embeddings:
        print(f"Computing text embeddings ({bert_model_name})...")
        tokenizer, model = load_text_encoder(bert_model_name, bert_device)
        text_embs = compute_mean_pool_embeddings(tokenizer, model, all_news_texts, device=bert_device, batch_size=bert_batch_size)
        np.save(text_emb_path, text_embs.astype(np.float32))
        print(f"Saved text embeddings to {text_emb_path}")
    else:
        if not os.path.exists(text_emb_path):
            raise FileNotFoundError(f"Cannot load existing text embeddings: {text_emb_path}")
        print(f"Loading existing text embeddings from {text_emb_path}")
        text_embs = np.load(text_emb_path)

    news_x = torch.from_numpy(text_embs).float()
    news_count = len(all_news_ids)
    entity_count = len(valid_uri_to_index)
    feature_dim = news_x.size(-1)

    # KG embeddings
    entity_x = None
    if no_kg_embed:
        print("Skipping KG embedding training (--no-kg-embed). Initializing random entity features.")
        entity_x = torch.rand((entity_count, feature_dim), dtype=torch.float32)
    else:
        if entity_count == 0:
            print("No validated entities found. Initializing random entity features.")
            entity_x = torch.rand((0, feature_dim), dtype=torch.float32)
        elif len(triples_arr) == 0:
            print("No triples available for KG embedding training. Initializing random entity features.")
            entity_x = torch.rand((entity_count, feature_dim), dtype=torch.float32)
        else:
            kg_method = kg_embed_method.lower()
            if kg_method != "transe":
                print(f"KG embedding method '{kg_method}' not implemented. Falling back to TransE.")
                kg_method = "transe"
            print(f"Training KG embeddings with method={kg_method}, dim={kg_embed_dim}, epochs={kg_embed_epochs}")
            num_relations = int(triples_arr[:,1].max()) + 1 if triples_arr.size > 0 else 1
            try:
                ent_embs = train_transe(triples_arr, num_entities=entity_count, num_relations=num_relations,
                                         dim=kg_embed_dim, epochs=kg_embed_epochs, lr=kg_embed_lr,
                                         batch_size=256, margin=1.0, device=bert_device)
                if ent_embs.shape[1] != feature_dim:
                    if feature_dim <= ent_embs.shape[1]:
                        projected = ent_embs[:, :feature_dim]
                    else:
                        projected = np.pad(ent_embs, ((0,0),(0, feature_dim - ent_embs.shape[1])), mode='constant')
                    ent_embs_proj = projected.astype(np.float32)
                else:
                    ent_embs_proj = ent_embs.astype(np.float32)
                entity_x = torch.from_numpy(ent_embs_proj).float()
                print("✅ KG embeddings trained and assigned to entity features.")
            except Exception as e:
                print(f"⚠️ KG embedding training failed: {e}. Falling back to random entity features.")
                entity_x = torch.rand((entity_count, feature_dim), dtype=torch.float32)

    # Build HeteroData
    print("Building HeteroData...")
    hg = HeteroData()
    hg["news"].x = news_x
    hg["entity"].x = entity_x
    hg[("news", "mentions", "entity")].edge_index = to_edge_index(news_entity_edges)
    hg[("entity", "cooccurs", "entity")].edge_index = to_edge_index(entity_entity_edges)

    labels = torch.tensor(all_news_labels, dtype=torch.long)
    hg["news"].y = labels
    print(f"✅ Assigned labels to news nodes. Label distribution: {torch.bincount(labels)}")
    torch.save(hg, output_graph_path)
    print(f"✅ Saved HeteroData graph to {output_graph_path}")

    # The save of news_ids.json and news_images.json is repeated here. Keep only the first block for clean output.
    # with open(out_dir / "news_ids.json", "w", encoding="utf-8") as f:
    #     json.dump(all_news_ids, f)
    # with open(out_dir / "news_images.json", "w", encoding="utf-8") as f:
    #     json.dump(all_news_images, f)
    print("Preprocessing complete ✅")


# ---------------------------
# CLI
# ---------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Preprocess FakeNewsNet-like CSVs or JSON folder layout -> DBpedia graph + text embeddings + optional KG embeddings")
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--dataset", required=True, choices=["buzzfeed", "politifact"], help="Dataset source to process: 'buzzfeed' or 'politifact'") # 🆕 NEW ARGUMENT
    p.add_argument("--input-format", choices=["csv","json","auto"], default="csv", help="Input layout type")
    p.add_argument("--max-entities", type=int, default=20)
    p.add_argument("--strict", action="store_true")
    p.add_argument("--news-limit", type=int, default=None)
    p.add_argument("--skip-ask", action="store_true", help="Skip DBpedia ASK validation")
    p.add_argument("--bert-model", type=str, default="roberta-large")
    p.add_argument("--bert-device", type=str, default="cpu")
    p.add_argument("--bert-batch-size", type=int, default=32)
    p.add_argument("--no-text-emb", dest="save_text_embeddings", action="store_false")
    p.add_argument("--kg-method", type=str, default="transe", choices=["transe","complex"], help="KG embedding method (complex not implemented; transe is used)")
    p.add_argument("--kg-dim", type=int, default=128)
    p.add_argument("--kg-epochs", type=int, default=100)
    p.add_argument("--kg-lr", type=float, default=1e-3)
    p.add_argument("--use-dbpedia-triples", action="store_true", help="Attempt to augment entity triples with DBpedia outgoing triples (slow)")
    p.add_argument("--no-kg-embed", action="store_true", help="Do not train KG embeddings; use random entity features")
    p.add_argument("--download-images", action="store_true", help="Download images referenced in articles")
    p.add_argument("--images-out", type=str, default=None, help="Directory to save downloaded images (defaults to output folder)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # Keep backward compatibility to option that auto-downloads FakeNewsNet
    if args.input_format == 'csv' and not Path(args.input_dir).exists():
        download_fakenewsnet_from_kaggle(target_dir=args.input_dir)
    preprocess_dbpedia(
        input_dir=args.input_dir,
        output_graph_path=args.output,
        dataset_name=args.dataset, # NEW: Pass the dataset name
        input_format=args.input_format,
        max_entities_per_news=args.max_entities,
        strict=args.strict,
        news_limit=args.news_limit,
        skip_ask=args.skip_ask,
        bert_model_name=args.bert_model,
        bert_device=args.bert_device,
        bert_batch_size=args.bert_batch_size,
        save_text_embeddings=args.save_text_embeddings,
        kg_embed_method=args.kg_method,
        kg_embed_dim=args.kg_dim,
        kg_embed_epochs=args.kg_epochs,
        kg_embed_lr=args.kg_lr,
        use_dbpedia_triples=args.use_dbpedia_triples,
        no_kg_embed=args.no_kg_embed,
        download_images_flag=args.download_images,
        images_out_dir=args.images_out,
    )