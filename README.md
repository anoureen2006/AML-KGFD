# AML-KGFD: Adversarial Multimodal Learning on Knowledge Graphs for Robust Fake News Detection

This repository contains the official implementation of **AML-KGFD**, a multimodal fake news detection framework that integrates **Large Language Models (LLMs)**, **visual features**, **knowledge graphs**, and **adversarial training**.

📄 **Paper**:  
*Adversarial Multimodal Learning on Knowledge Graphs for Robust Fake News Detection*  
*(submitted for publication)*

---

## 🔍 Overview

Fake news often contains subtle linguistic, visual, and factual inconsistencies that make it difficult to detect using unimodal or purely content-based approaches. AML-KGFD addresses this challenge by:

- Leveraging **LLMs (Meta-Llama-3-8B-Instruct)** for deep semantic understanding of news text
- Extracting **visual features** using a **Vision Transformer (ViT)**
- Grounding news content in **DBpedia knowledge graphs**
- Applying **Projected Gradient Descent (PGD)** adversarial training to improve robustness
- Modeling heterogeneous relations using a **Heterogeneous Graph Transformer (HGT)**

The framework achieves state-of-the-art performance on the **FakeNewsNet** dataset.

---

## 🧠 Model Architecture

The AML-KGFD pipeline consists of the following stages:

1. **Text Feature Extraction**  
   News articles are encoded using a pretrained LLaMA-based sentence embedding model.

2. **Image Feature Extraction**  
   Associated images are processed using a Vision Transformer (ViT) after CLIP-based preprocessing.

3. **Cross-Modal Fusion**  
   Text and image embeddings are projected into a shared latent space and fused using cross-modal attention.

4. **Knowledge Graph Construction**  
   Named entities are extracted from news text and linked to DBpedia to form a heterogeneous graph.

5. **Graph Reasoning**  
   A Heterogeneous Graph Transformer (HGT) propagates relational information across news and entity nodes.

6. **Adversarial Training**  
   PGD-based adversarial perturbations are applied to node embeddings during training.

---

## 📊 Dataset

We use the **FakeNewsNet** dataset, which includes:
- **Politifact**
- **BuzzFeed**

Each news article includes:
- Text content
- Associated images
- Binary labels (Real / Fake)

Datasets are **not included** in this repository.  
> Please obtain FakeNewsNet from the original authors.

---

## ⚙️ Requirements

- Python ≥ 3.9  
- PyTorch  
- HuggingFace Transformers  
- PyTorch Geometric  
- spaCy  
- NetworkX  
- NumPy, SciPy, scikit-learn

(Exact versions will be provided in `requirements.txt`.)

---

## 🚀 Training

To train the AML-KGFD model:

```bash
python train.py --dataset politifact --adv pgd
