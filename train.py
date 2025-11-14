#!/usr/bin/env python3
"""
Modified AMLKGFD training script with external adversarial training (FGM/PGD from adv.py),
and utilities to save confusion matrix figures and classification reports for paper figures.
"""
import argparse
import logging
import numpy as np
import random
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from model import AMLKGFD
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path
import matplotlib.pyplot as plt
import os
from adv import FGM, PGD  # your adv.py: FGM(epsilon=...), PGD(epsilon, alpha, steps)
import json
from sklearn.metrics import roc_curve, auc

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def save_confusion_matrix_png(cm: np.ndarray, labels: list, out_path: str, title: str = "Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_title(title)
    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(int(cm[i, j]), 'd'),
                    ha="center", va="center")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    logger.info(f"Saved confusion matrix PNG to: {out_path}")


def save_classification_report_txt(report_str: str, out_path: str):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report_str)
    logger.info(f"Saved classification report to: {out_path}")


def train_epoch(model, loader, optimizer, loss_fn, device,
                news_text_extra, news_image_extra,
                pgd=None, fgm=None,
                max_grad_norm=None):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        x_news = batch['news'].x
        mask = batch['news'].train_mask
        labels = batch['news'].y
        labels_masked = labels[mask]
        x_orig = x_news.detach().clone()
        batch['news'].x = x_news.detach().clone().requires_grad_(True)

        def forward_fn(x_adv):
            x_dict_local = dict(batch.x_dict)
            x_dict_local['news'] = x_adv
            logits_all, _ = model(
                x_dict_local, batch.edge_index_dict,
                news_text_extra=news_text_extra,
                news_image_extra=news_image_extra
            )
            return logits_all

        if pgd is not None:
            x_adv = pgd.attack(batch['news'].x, loss_fn, forward_fn, mask, labels_masked)
            logits_adv = forward_fn(x_adv)
            loss = loss_fn(logits_adv[mask], labels_masked)
            loss.backward()

        elif fgm is not None:
            logits_clean = forward_fn(batch['news'].x)
            loss_clean = loss_fn(logits_clean[mask], labels_masked)
            optimizer.zero_grad()
            loss_clean.backward(retain_graph=True)

            x_adv = fgm.attack(batch['news'].x)
            logits_adv = forward_fn(x_adv)
            loss_adv = loss_fn(logits_adv[mask], labels_masked)
            optimizer.zero_grad()
            loss_adv.backward()
            loss = loss_adv

            try:
                restored = fgm.restore()
                if restored is not None:
                    batch['news'].x = restored.detach()
                else:
                    batch['news'].x = x_orig.detach()
            except Exception:
                batch['news'].x = x_orig.detach()

        else:
            logits = forward_fn(batch['news'].x)
            loss = loss_fn(logits[mask], labels_masked)
            loss.backward()

        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        if pgd is not None or fgm is None:
            batch['news'].x = x_orig.detach()

        total_loss += (loss.item() / (mask.sum().item() + 1e-12))
        n_batches += 1

    return total_loss / max(n_batches, 1)


def evaluate(model, data, mask, device, news_text_extra, news_image_extra):
    model.eval()
    with torch.no_grad():
        logits, _ = model(data.x_dict, data.edge_index_dict,
                          news_text_extra=news_text_extra,
                          news_image_extra=news_image_extra)
        out = logits[mask]
        pred = out.argmax(dim=-1)
        labels = data['news'].y[mask]
        correct = (pred == labels).sum().item()
        return correct / (mask.sum().item() + 1e-12)


def evaluate_full_metrics(model, data, mask, device, news_text_extra, news_image_extra):
    model.eval()
    with torch.no_grad():
        logits, _ = model(data.x_dict, data.edge_index_dict,
                          news_text_extra=news_text_extra,
                          news_image_extra=news_image_extra)
        out = logits[mask]
        pred = out.argmax(dim=-1).cpu().numpy()
        labels = data['news'].y[mask].cpu().numpy()

    acc = (pred == labels).mean() if labels.size > 0 else 0.0
    report = classification_report(labels, pred, digits=4, zero_division=0)
    cm = confusion_matrix(labels, pred) if labels.size > 0 else np.zeros((2, 2), dtype=int)
    return acc, report, cm


def evaluate_by_source(model, data, test_mask, device, news_text_extra, news_image_extra):
    if not hasattr(data['news'], 'source'):
        logger.warning("No 'source' attribute in data['news']; skipping per-source evaluation.")
        return {}

    raw = data['news'].source
    if isinstance(raw, torch.Tensor):
        arr = raw.cpu().numpy()
        if arr.dtype.type == np.bytes_:
            sources = np.array([b.decode('utf-8', errors='ignore') for b in arr])
        else:
            sources = arr.astype(str)
    else:
        sources = np.array(raw)

    test_idx = np.where(test_mask.cpu().numpy())[0]
    if test_idx.size == 0:
        return {}

    results = {}
    for src in np.unique(sources[test_idx]):
        submask = torch.zeros_like(test_mask, dtype=torch.bool)
        idxs = np.where((sources == src) & (test_mask.cpu().numpy()))[0]
        if idxs.size == 0:
            continue
        submask[idxs] = True
        acc, rep, cm = evaluate_full_metrics(model, data, submask, device, news_text_extra, news_image_extra)
        results[src] = (acc, rep, cm, int(submask.sum().item()))
    return results


def train(args):
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    device = torch.device(args.device)
    logger.info(f"✅ Using device: {device}")

    DATA_ROOT = Path("data") / args.dataset
    GRAPH_PATH = DATA_ROOT / f"{args.dataset}_graph.pt"
    EMBEDDINGS_PATH = DATA_ROOT / "news_text_llama.npy"
    IMAGE_EMBEDDINGS_PATH = DATA_ROOT / "news_images_clip.npy"

    if not GRAPH_PATH.exists():
        logger.error(f"Missing graph file: {GRAPH_PATH}")
        return
    if not EMBEDDINGS_PATH.exists():
        logger.error(f"Missing embeddings file: {EMBEDDINGS_PATH}")
        return
    if not IMAGE_EMBEDDINGS_PATH.exists():
        logger.error(f"Missing image embeddings file: {IMAGE_EMBEDDINGS_PATH}")
        return
    data = torch.load(GRAPH_PATH)
    NUM_NEWS = int(data['news'].num_nodes)
    logger.info(f"✅ Training on dataset: {args.dataset.upper()} (files are in {DATA_ROOT})")

    # Load actual news titles/text for qualitative examples
    NEWS_JSON_PATH = DATA_ROOT / "news_text.json"
    if NEWS_JSON_PATH.exists():
        with open(NEWS_JSON_PATH, "r", encoding="utf-8") as f:
            news_json = json.load(f)
        sample_texts = [news_json.get(str(i), f"Sample {i}") for i in range(NUM_NEWS)]
        logger.info("Loaded actual news titles for qualitative examples.")
    else:
        sample_texts = [f"Sample {i}" for i in range(NUM_NEWS)]
        logger.warning("No news_text.json found, using generic sample names.")

    llama_np = np.load(EMBEDDINGS_PATH)
    img_np = np.load(IMAGE_EMBEDDINGS_PATH)

    data['news'].x = torch.tensor(llama_np, dtype=torch.float)
    news_text_extra = data['news'].x.to(device)
    news_image_extra = torch.tensor(img_np, dtype=torch.float).to(device)

    labels_np = data['news'].y.cpu().numpy()
    idx = np.arange(len(labels_np))
    train_idx, temp_idx, y_train, y_temp = train_test_split(idx, labels_np, stratify=labels_np, test_size=0.4, random_state=42)
    val_idx, test_idx, y_val, y_test = train_test_split(temp_idx, y_temp, stratify=y_temp, test_size=0.5, random_state=42)

    data['news'].train_mask = torch.zeros(NUM_NEWS, dtype=torch.bool)
    data['news'].val_mask = torch.zeros(NUM_NEWS, dtype=torch.bool)
    data['news'].test_mask = torch.zeros(NUM_NEWS, dtype=torch.bool)
    data['news'].train_mask[train_idx] = True
    data['news'].val_mask[val_idx] = True
    data['news'].test_mask[test_idx] = True

    in_dims = {nt: int(data[nt].x.shape[1]) for nt in data.node_types}
    model = AMLKGFD(
        in_dims=in_dims,
        hidden_dim=args.hidden_dim,
        num_heads=2,
        num_layers=2,
        metadata=data.metadata(),
        backend="hgt",
        news_extra_dim=news_image_extra.shape[1],
        proj_dim=256,
        dropout=args.dropout,
        num_classes=2,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    labels_train = data['news'].y[data['news'].train_mask].cpu().numpy()
    class_counts = np.bincount(labels_train, minlength=2)
    class_counts = np.where(class_counts == 0, 1, class_counts)
    class_weights = 1.0 / (class_counts + 1e-8)
    class_weights = class_weights / class_weights.sum() * len(class_counts)
    class_weights_t = torch.tensor(class_weights, dtype=torch.float).to(device)

    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights_t, label_smoothing=args.label_smoothing, reduction='sum')

    pgd = PGD(epsilon=args.pgd_epsilon, alpha=args.pgd_alpha, steps=args.pgd_steps) if args.use_pgd else None
    fgm = FGM(epsilon=args.fgm_epsilon) if args.use_fgm else None

    loader = DataLoader([data], batch_size=args.batch_size, shuffle=True)

    best_val = 0.0
    best_state = None
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    for epoch in range(args.epochs):
        use_adv = (pgd is not None or fgm is not None) and (epoch >= args.warmup_epochs)

        train_loss = train_epoch(
            model, loader, optimizer, loss_fn, device,
            news_text_extra, news_image_extra,
            pgd if use_adv else None,
            fgm if use_adv else None,
            max_grad_norm=args.max_grad_norm
        )

        data_dev = data.clone()
        for nt in data_dev.node_types:
            if 'x' in data_dev[nt]:
                data_dev[nt].x = data_dev[nt].x.to(device)
        val_acc = evaluate(model, data_dev, data_dev['news'].val_mask, device, news_text_extra, news_image_extra)

        logger.info(f"Epoch {epoch+1}/{args.epochs} | Loss {train_loss:.4f} | Val Acc {val_acc:.4f} | Adv={use_adv}")

        scheduler.step()

        if val_acc > best_val + 1e-6:
            best_val = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            logger.info("⭐ Updated best model.")

    if best_state:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        logger.info("Loaded best model weights.")
    else:
        logger.warning("No best_state saved; using final model weights.")

    data_dev = data.clone()
    for nt in data_dev.node_types:
        if 'x' in data_dev[nt]:
            data_dev[nt].x = data_dev[nt].x.to(device)

    test_acc, test_report, test_cm = evaluate_full_metrics(
        model, data_dev, data_dev['news'].test_mask, device, news_text_extra, news_image_extra
    )

    logger.info("\n" + "=" * 60)
    logger.info("FINAL TEST RESULTS (OVERALL/AGGREGATED DATASET)")
    logger.info("=" * 60)
    logger.info(f"FINAL TEST ACCURACY: {test_acc:.4f} (N={int(data_dev['news'].test_mask.sum().item())})")
    logger.info("\nCLASSIFICATION REPORT:\n" + test_report)
    logger.info("CONFUSION MATRIX:\n" + str(test_cm))

    base_prefix = f"{args.dataset}_results"
    save_confusion_matrix_png(test_cm, labels=["Real", "Fake"], out_path=f"{base_prefix}_confusion_overall.png",
                              title=f"{args.dataset.upper()} - Confusion Matrix (Overall)")
    save_classification_report_txt(test_report, f"{base_prefix}_classification_report_overall.txt")

    source_results = evaluate_by_source(
        model, data_dev, data_dev['news'].test_mask, device, news_text_extra, news_image_extra
    )

    if source_results:
        logger.info("\n" + "=" * 60)
        logger.info("FINAL TEST RESULTS (PER-SOURCE BREAKDOWN)")
        logger.info("=" * 60)

        for source, (acc, rep, cm, n_samples) in source_results.items():
            logger.info(f"\n--- SOURCE: {source.upper()} (N={n_samples}) ---")
            logger.info(f"TEST ACCURACY: {acc:.4f}")
            logger.info("CLASSIFICATION REPORT:\n" + rep)
            logger.info("CONFUSION MATRIX:\n" + str(cm))

            safe_src = "".join(c for c in source if c.isalnum() or c in ("_", "-")).lower()
            save_confusion_matrix_png(cm, labels=["Real", "Fake"],
                                      out_path=f"{args.dataset}_{safe_src}_confusion.png",
                                      title=f"{args.dataset.upper()} - {source} Confusion Matrix")
            save_classification_report_txt(rep, f"{args.dataset}_{safe_src}_classification_report.txt")
    else:
        logger.info("No per-source results available (missing 'source' attribute or no test samples).")

    # === Additional Results for Paper Figures ===
    model.eval()
    with torch.no_grad():
        logits, _ = model(data_dev.x_dict, data_dev.edge_index_dict,
                          news_text_extra=news_text_extra,
                          news_image_extra=news_image_extra)
        out = logits[data_dev['news'].test_mask]
        probs = F.softmax(out, dim=-1)[:, 1].cpu().numpy()
        preds = out.argmax(dim=-1).cpu().numpy()
        labels = data_dev['news'].y[data_dev['news'].test_mask].cpu().numpy()

    # ---- ROC Curve ----
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, lw=2, label=f'AUC = {roc_auc:.3f}')
    plt.plot([0, 1], [0, 1], linestyle='--', lw=2)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve ({args.dataset.upper()})')
    plt.legend(loc='lower right')
    plt.tight_layout()
    roc_path = f"{args.dataset}_roc_curve.png"
    plt.savefig(roc_path, dpi=300)
    plt.close()
    logger.info(f"✅ Saved ROC curve to: {roc_path} (AUC={roc_auc:.3f})")

    # ---- Qualitative Samples ----
    sample_idx = np.random.choice(len(labels), min(5, len(labels)), replace=False)
    sample_file = f"{args.dataset}_sample_predictions.txt"
    with open(sample_file, "w", encoding="utf-8") as f:
        f.write("Headline\tPredicted\tActual\tConfidence\n")
        f.write("=" * 80 + "\n")
        for i in sample_idx:
            pred_label = "Fake" if preds[i] == 1 else "Real"
            true_label = "Fake" if labels[i] == 1 else "Real"
            conf = float(probs[i])
            headline = sample_texts[test_idx[i]] if i < len(test_idx) else f"Sample {i}"
            f.write(f"{headline[:80].replace(chr(9), ' ')}\t{pred_label}\t{true_label}\t{conf:.3f}\n")
    logger.info(f"💾 Saved qualitative sample predictions to: {sample_file}")

    logger.info("All evaluations complete.")


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["buzzfeed", "politifact", "fakenewsnet_combined"])
    p.add_argument("--use-pgd", action="store_true")
    p.add_argument("--use-fgm", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--weight-decay", type=float, default=2e-4)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--pgd-epsilon", type=float, default=0.02)
    p.add_argument("--fgm-epsilon", type=float, default=0.1)
    p.add_argument("--pgd-alpha", type=float, default=0.02)
    p.add_argument("--pgd-steps", type=int, default=3)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    return p.parse_args()


if __name__ == "__main__":
    args = parse()
    train(args)
