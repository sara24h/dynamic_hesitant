import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import os
from tqdm import tqdm
import numpy as np
from typing import List, Tuple
import warnings
import argparse
import json
import random
import time
import matplotlib.pyplot as plt
import seaborn as sns
import torch.distributed as dist

#from metrics_utils import plot_roc_and_f1
from old_dataset_utils import (
    UADFVDataset, CustomGenAIDataset, NewGenAIDataset,
    create_dataloaders, get_sample_info
)
from visualization_utils import generate_visualizations
from efficiency_utils import Stopwatch, summarize_training_times

warnings.filterwarnings("ignore")

# ================== UTILITY FUNCTIONS ==================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

# ================== DISTRIBUTED SETUP ==================
def setup_distributed():
    """Detect if we're running under torchrun. Returns (rank, local_rank, world_size, is_dist)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size, True
    else:
        # Single GPU / CPU fallback
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        return 0, 0, 1, False

def cleanup_distributed(is_dist):
    if is_dist and dist.is_initialized():
        dist.destroy_process_group()

def is_main_process(rank):
    return rank == 0

# ================== UNIFIED FINAL EVALUATION (DISTRIBUTED) ==================
def final_evaluation_unified(model, test_loader, device, save_dir, model_names, args):

    model.eval()
    os.makedirs(save_dir, exist_ok=True)

    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = 0
        world_size = 1

    test_dataset = test_loader.dataset
    num_samples = len(test_dataset)

    # Split across ranks
    start_idx = rank * num_samples // world_size
    end_idx   = (rank + 1) * num_samples // world_size

    print(f"\n[Rank {rank}/{world_size}] Final Eval on samples [{start_idx}, {end_idx}) / {num_samples}")

    all_y_true = []
    all_y_score = []
    all_y_pred = []
    all_model_weights = []
    all_per_model_logits = []
    all_indices = []
    all_paths = []

    with torch.no_grad():
        for i in tqdm(range(start_idx, end_idx), desc=f"Final Eval [rank {rank}]"):
            try:
                image, label = test_dataset[i]
            except Exception as e:
                print(f"Error loading sample {i}: {e}")
                continue

            # --- robust path extraction ---
            path = f"sample_{i}.png"
            try:
                if hasattr(test_dataset, 'indices') and hasattr(test_dataset, 'dataset'):
                    original_idx = test_dataset.indices[i]
                    res = get_sample_info(test_dataset.dataset, original_idx)
                    if isinstance(res, tuple):
                        for v in res:
                            if isinstance(v, str) and ('.' in v or '/' in v):
                                path = v
                                break
                elif hasattr(test_dataset, 'samples'):
                    path = test_dataset.samples[i][0]
                elif hasattr(test_dataset, 'imgs'):
                    path = test_dataset.imgs[i][0]
            except Exception:
                pass

            image_tensor = image.unsqueeze(0).to(device)
            label_int = int(label)

            output, final_weights, _, _ = model(image_tensor, return_details=True)

            # per-model logits (all 3 models, regardless of routing)
            per_model_logits_this = []
            for m_idx in range(model.num_models):
                x_n = model.normalizations(image_tensor, m_idx)
                with torch.no_grad():
                    out_m = model.models[m_idx](x_n)
                    if isinstance(out_m, (tuple, list)):
                        out_m = out_m[0]
                per_model_logits_this.append(out_m.squeeze().item())

            prob = torch.sigmoid(output.squeeze()).item()
            pred_int = int(prob > 0.5)

            all_y_true.append(label_int)
            all_y_score.append(prob)
            all_y_pred.append(pred_int)
            all_model_weights.append(final_weights.squeeze(0).cpu().numpy().tolist())
            all_per_model_logits.append(per_model_logits_this)
            all_indices.append(i)
            all_paths.append(path)

    # --- Save partial results per rank ---
    partial = {
        "rank": rank,
        "indices": all_indices,
        "y_true": all_y_true,
        "y_score": all_y_score,
        "y_pred": all_y_pred,
        "model_weights": all_model_weights,
        "per_model_logits": all_per_model_logits,
        "paths": all_paths,
    }
    partial_path = os.path.join(save_dir, f"partial_rank{rank}.json")
    with open(partial_path, 'w') as f:
        json.dump(partial, f)

    # --- Barrier: wait for all ranks to write partials ---
    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    # --- Only rank 0 merges and saves final files ---
    if rank != 0:
        return 0.0, None, None

    merged = {
        "indices": [], "y_true": [], "y_score": [], "y_pred": [],
        "model_weights": [], "per_model_logits": [], "paths": [],
    }
    for r in range(world_size):
        p = os.path.join(save_dir, f"partial_rank{r}.json")
        with open(p) as f:
            d = json.load(f)
        for key in merged:
            merged[key].extend(d[key])
        os.remove(p)

    # Sort by original index so ordering is consistent
    order = np.argsort(merged["indices"]).tolist()
    for key in merged:
        merged[key] = [merged[key][i] for i in order]

    y_true_np  = np.array(merged["y_true"])
    y_score_np = np.array(merged["y_score"])
    y_pred_np  = np.array(merged["y_pred"])
    weights_np = np.array(merged["model_weights"])
    paths      = merged["paths"]

    # --- Metrics ---
    TP = int(((y_true_np == 1) & (y_pred_np == 1)).sum())
    TN = int(((y_true_np == 0) & (y_pred_np == 0)).sum())
    FP = int(((y_true_np == 0) & (y_pred_np == 1)).sum())
    FN = int(((y_true_np == 1) & (y_pred_np == 0)).sum())

    total_samples  = len(y_true_np)
    correct_count  = TP + TN
    acc            = 100.0 * correct_count / total_samples if total_samples else 0.0

    precision_real = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall_real    = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1_real        = 2*precision_real*recall_real/(precision_real+recall_real) if (precision_real+recall_real) > 0 else 0

    precision_fake = TN / (TN + FN) if (TN + FN) > 0 else 0
    recall_fake    = TN / (TN + FP) if (TN + FP) > 0 else 0
    f1_fake        = 2*precision_fake*recall_fake/(precision_fake+recall_fake) if (precision_fake+recall_fake) > 0 else 0

    macro_precision = (precision_real + precision_fake) / 2
    macro_recall    = (recall_real + recall_fake) / 2
    macro_f1        = (f1_real + f1_fake) / 2
    balanced_acc    = ((recall_real + recall_fake) / 2) * 100

    # --- Confusion Matrix Plot ---
    cm = np.array([[TN, FP], [FN, TP]])
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Predicted Fake', 'Predicted Real'],
                yticklabels=['Actual Fake', 'Actual Real'],
                cbar=True, annot_kws={"size": 16})
    plt.title(f'Confusion Matrix\nAccuracy: {acc:.2f}% | Balanced Acc: {balanced_acc:.2f}% | Macro-F1: {macro_f1:.4f}',
              fontsize=13, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    cm_path = os.path.join(save_dir, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Confusion Matrix saved to: {cm_path}")

    # --- Print final results ---
    print(f"\n{'='*70}")
    print("FINAL RESULTS")
    print(f"{'='*70}")
    print(f"Accuracy          : {acc:.2f}%")
    print(f"Balanced Accuracy : {balanced_acc:.2f}%")
    print(f"Macro-F1          : {macro_f1:.4f}")
    print()
    print(f"{'Class':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
    print("-" * 45)
    print(f"{'Fake (0)':<12} {precision_fake:10.4f} {recall_fake:10.4f} {f1_fake:10.4f}")
    print(f"{'Real (1)':<12} {precision_real:10.4f} {recall_real:10.4f} {f1_real:10.4f}")
    print("-" * 45)
    print(f"{'Macro Avg':<12} {macro_precision:10.4f} {macro_recall:10.4f} {macro_f1:10.4f}")
    print(f"\nCorrect Predictions  : {correct_count} ({acc:.2f}%)")
    print(f"Incorrect Predictions: {total_samples - correct_count} ({100 - acc:.2f}%)")
    print("="*70)

    # --- Activation stats ---
    if len(weights_np) > 0:
        activation_threshold = 1e-4
        active_mask = (weights_np > activation_threshold).astype(float)
        activation_rates = active_mask.mean(axis=0) * 100
        avg_weights = weights_np.mean(axis=0)
        max_weights = weights_np.max(axis=0)

        print(f"\n{'='*70}")
        print("MODEL ACTIVATION STATISTICS (Final Evaluation)")
        print(f"{'='*70}")
        for i, name in enumerate(model_names):
            act_pct = activation_rates[i]
            bar_length = int(act_pct / 2)
            bar = '█' * bar_length + '░' * (50 - bar_length)
            print(f"  {i+1:2d}. {name:<30}: {act_pct:6.2f}%  | {avg_weights[i]:.6f}  | {max_weights[i]:.6f}")
            print(f"      [{bar}]")
        print(f"  {'Overall Average':<35} {activation_rates.mean():6.2f}%")

        active_per_sample = active_mask.sum(axis=1)
        print(f"\n  Active Models Per Sample:")
        print(f"    Min:    {int(active_per_sample.min())}")
        print(f"    Max:    {int(active_per_sample.max())}")
        print(f"    Mean:   {active_per_sample.mean():.2f}")
        print(f"    Median: {np.median(active_per_sample):.1f}")

        unique_counts, count_freq = np.unique(active_per_sample.astype(int), return_counts=True)
        print(f"\n  Distribution of Active Model Count:")
        for count, freq in zip(unique_counts, count_freq):
            pct = 100.0 * freq / len(weights_np)
            print(f"    {count} model(s): {freq:5d} samples ({pct:5.2f}%)")

        activation_stats = {
            "activation_rates_pct": {name: float(activation_rates[i]) for i, name in enumerate(model_names)},
            "average_weights": {name: float(avg_weights[i]) for i, name in enumerate(model_names)},
            "max_weights": {name: float(max_weights[i]) for i, name in enumerate(model_names)},
            "active_per_sample_stats": {
                "min": int(active_per_sample.min()),
                "max": int(active_per_sample.max()),
                "mean": float(active_per_sample.mean()),
                "median": float(np.median(active_per_sample)),
            },
            "per_sample_weights": weights_np.tolist(),
        }
        activation_json_path = os.path.join(save_dir, "model_activation_stats.json")
        with open(activation_json_path, 'w', encoding='utf-8') as f:
            json.dump(activation_stats, f, indent=2, ensure_ascii=False)
        print(f"Model activation stats saved: {activation_json_path}")

    # --- prediction_log.txt ---
    lines = []
    lines.append("="*100)
    lines.append("SAMPLE-BY-SAMPLE PREDICTIONS (For McNemar Test Comparison):")
    lines.append("="*100)
    lines.append(f"{'ID':<10} {'Filename':<60} {'True':<10} {'Pred':<10} {'Correct':<10}")
    lines.append("-"*100)
    for idx, (t, p, path) in enumerate(zip(merged["y_true"], merged["y_pred"], paths)):
        filename = os.path.basename(path)
        if len(filename) > 55:
            filename = filename[:25] + "..." + filename[-27:]
        correct_str = "Yes" if t == p else "No"
        lines.append(f"{idx+1:<10} {filename:<60} {t:<10} {p:<10} {correct_str:<10}")

    output_str = ["-" * 100, "SUMMARY STATISTICS:", "-" * 100,
                  f"Overall Accuracy: {acc:.2f}%",
                  f"Balanced Accuracy: {balanced_acc:.2f}%",
                  f"Macro F1-Score: {macro_f1:.4f}",
                  "\n--- Real (1) Class Metrics ---",
                  f"Precision (Real): {precision_real:.4f}",
                  f"Recall (Real):    {recall_real:.4f}",
                  f"F1-Score (Real):  {f1_real:.4f}",
                  "\n--- Fake (0) Class Metrics ---",
                  f"Precision (Fake): {precision_fake:.4f}",
                  f"Recall (Fake):    {recall_fake:.4f}",
                  f"F1-Score (Fake):  {f1_fake:.4f}",
                  f"\nCorrect Predictions: {correct_count} ({acc:.2f}%)",
                  f"Incorrect Predictions: {total_samples - correct_count} ({100-acc:.2f}%)"]
    output_str.extend(lines)
    with open(os.path.join(save_dir, 'prediction_log.txt'), 'w') as f:
        f.write("\n".join(output_str))
    print(f"✅ Prediction log saved")

    # --- ROC data ---
    roc_json_path = os.path.join(save_dir, "roc_data_test.json")
    with open(roc_json_path, 'w', encoding='utf-8') as f:
        json.dump({
            "metadata": {
                "seed": args.seed, "dataset": args.dataset,
                "num_samples": int(total_samples),
                "positive_count": int(np.sum(y_true_np)),
                "negative_count": int(total_samples - np.sum(y_true_np)),
                "model": "fuzzy_hesitant_ensemble",
            },
            "y_true": y_true_np.tolist(),
            "y_score": y_score_np.tolist(),
            "y_pred": y_pred_np.tolist(),
        }, f, indent=2, ensure_ascii=False)
    print(f"ROC data saved (JSON): {roc_json_path}")

    roc_txt_path = os.path.join(save_dir, "roc_data_test.txt")
    with open(roc_txt_path, 'w', encoding='utf-8') as f:
        f.write("y_true\ty_score\ty_pred\n")
        for t, s, p in zip(y_true_np, y_score_np, y_pred_np):
            f.write(f"{int(t)}\t{s:.6f}\t{int(p)}\n")
    print(f"ROC data saved (TXT):  {roc_txt_path}")

    # --- per_model_predictions.json (KEY FILE for error correlation) ---
    if len(merged["per_model_logits"]) > 0:
        per_model_path = os.path.join(save_dir, "per_model_predictions.json")
        per_model_data = {
            "metadata": {
                "seed": args.seed,
                "dataset": args.dataset,
                "num_samples": int(total_samples),
                "note": "logits computed for all models on every sample (regardless of routing mask)",
            },
            "y_true": merged["y_true"],
            "per_model_logits": [[float(x) for x in row] for row in merged["per_model_logits"]],
            "model_names": list(model_names),
        }
        with open(per_model_path, 'w', encoding='utf-8') as f:
            json.dump(per_model_data, f, indent=2, ensure_ascii=False)
        print(f"✅ Per-model predictions saved: {per_model_path}")

    # --- Visualizations (rank 0 only) ---
    vis_dir = os.path.join(save_dir, 'visualizations')
    generate_visualizations(
        model, test_loader, device, vis_dir, model_names,
        args.num_grad_cam_samples, args.num_lime_samples,
        args.dataset, is_main=True, args=args)

    return acc, y_true_np, y_score_np


# ================== MODEL CLASSES (unchanged) ==================
class MultiModelNormalization(nn.Module):
    def __init__(self, means: List[Tuple[float]], stds: List[Tuple[float]]):
        super().__init__()
        for i, (m, s) in enumerate(zip(means, stds)):
            self.register_buffer(f'mean_{i}', torch.tensor(m).view(1, 3, 1, 1))
            self.register_buffer(f'std_{i}', torch.tensor(s).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor, idx: int) -> torch.Tensor:
        return (x - getattr(self, f'mean_{idx}')) / getattr(self, f'std_{idx}')


class HesitantFuzzyMembership(nn.Module):
    def __init__(self, input_dim: int, num_models: int, num_memberships: int = 3, dropout: float = 0.3):
        super().__init__()
        self.num_models = num_models
        self.num_memberships = num_memberships
        self.feature_net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        self.membership_generator = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, num_models * num_memberships)
        )
        self.aggregation_weights = nn.Parameter(torch.ones(num_memberships) / num_memberships)

    def forward(self, x: torch.Tensor):
        features = self.feature_net(x).flatten(1)
        memberships = self.membership_generator(features)
        memberships = memberships.view(-1, self.num_models, self.num_memberships)
        memberships = torch.sigmoid(memberships)
        agg_weights = F.softmax(self.aggregation_weights, dim=0)
        final_weights = (memberships * agg_weights.view(1, 1, -1)).sum(dim=2)
        final_weights = F.softmax(final_weights, dim=1)
        return final_weights, memberships


class FuzzyHesitantEnsemble(nn.Module):
    def __init__(self, models, means, stds, num_memberships=3, freeze_models=True,
                 cum_weight_threshold=0.9, hesitancy_threshold=0.2):
        super().__init__()
        self.num_models = len(models)
        self.models = nn.ModuleList(models)
        self.normalizations = MultiModelNormalization(means, stds)
        self.hesitant_fuzzy = HesitantFuzzyMembership(
            input_dim=128, num_models=self.num_models, num_memberships=num_memberships)
        self.cum_weight_threshold = cum_weight_threshold
        self.hesitancy_threshold = hesitancy_threshold

        if freeze_models:
            for model in self.models:
                model.eval()
                for p in model.parameters():
                    p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        for model in self.models:
            model.eval()
        return self

    def _compute_mask_vectorized(self, final_weights, avg_hesitancy):
        sorted_weights, sorted_indices = torch.sort(final_weights, dim=1, descending=True)
        cum_weights = torch.cumsum(sorted_weights, dim=1)
        mask = (cum_weights <= self.cum_weight_threshold).float()
        mask[:, 0] = 1.0
        high_hesitancy_mask = (avg_hesitancy > self.hesitancy_threshold).unsqueeze(1)
        mask = torch.where(high_hesitancy_mask, torch.ones_like(mask), mask)
        final_mask = torch.zeros_like(final_weights)
        final_mask.scatter_(1, sorted_indices, mask)
        return final_mask

    def forward(self, x, return_details=False):
        final_weights, all_memberships = self.hesitant_fuzzy(x)
        hesitancy = all_memberships.var(dim=2, unbiased=False)
        avg_hesitancy = hesitancy.mean(dim=1)
        mask = self._compute_mask_vectorized(final_weights, avg_hesitancy)
        final_weights = final_weights * mask
        final_weights = final_weights / (final_weights.sum(dim=1, keepdim=True) + 1e-8)

        outputs = torch.zeros(x.size(0), self.num_models, 1, device=x.device)
        active_models = torch.any(final_weights > 0, dim=0).nonzero(as_tuple=True)[0]

        for i in active_models:
            x_n = self.normalizations(x, i.item())
            with torch.no_grad():
                out = self.models[i](x_n)
                if isinstance(out, (tuple, list)):
                    out = out[0]
            outputs[:, i] = out

        final_output = (outputs * final_weights.unsqueeze(-1)).sum(dim=1)
        if return_details:
            return final_output, final_weights, all_memberships, outputs
        return final_output, final_weights


# ================== MODEL LOADING ==================
def load_pruned_models(model_paths, device):
    try:
        from model.ResNet_pruned import ResNet_50_pruned_hardfakevsreal
    except ImportError:
        raise ImportError("Cannot import ResNet_50_pruned_hardfakevsreal")

    models = []
    rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
    if rank == 0:
        print(f"Loading {len(model_paths)} pruned models...")
    for i, path in enumerate(model_paths):
        if not os.path.exists(path):
            print(f" [WARNING] File not found: {path}")
            continue
        if rank == 0:
            print(f" [{i+1}/{len(model_paths)}] Loading: {os.path.basename(path)}")
        try:
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            model = ResNet_50_pruned_hardfakevsreal(masks=ckpt['masks'])
            model.load_state_dict(ckpt['model_state_dict'])
            model = model.to(device).eval()
            models.append(model)
        except Exception as e:
            print(f" [ERROR] Failed to load {path}: {e}")
    if len(models) == 0:
        raise ValueError("No models loaded!")
    return models


# ================== EVALUATION: single model (distributed-aware) ==================
@torch.no_grad()
def evaluate_single_model_exact(model, loader, device, name, mean, std):
    model.eval()
    normalizer = MultiModelNormalization([mean], [std]).to(device)

    test_dataset = loader.dataset
    num_samples = len(test_dataset)

    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank, world_size = 0, 1

    start = rank * num_samples // world_size
    end   = (rank + 1) * num_samples // world_size

    correct = 0
    total = 0
    for i in tqdm(range(start, end), desc=f"Evaluating {name} [rank {rank}]"):
        image, label = test_dataset[i]
        image = image.unsqueeze(0).to(device)
        image = normalizer(image, 0)
        out = model(image)
        if isinstance(out, (tuple, list)): out = out[0]
        pred = (out.squeeze() > 0).long().item()
        correct += int(pred == int(label))
        total += 1

    if dist.is_available() and dist.is_initialized():
        c_t = torch.tensor([correct], device=device, dtype=torch.long)
        t_t = torch.tensor([total], device=device, dtype=torch.long)
        dist.all_reduce(c_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(t_t, op=dist.ReduceOp.SUM)
        correct = c_t.item()
        total = t_t.item()

    acc = 100. * correct / max(total, 1)
    if rank == 0:
        print(f" {name}: {acc:.2f}%")
    return acc


@torch.no_grad()
def evaluate_accuracy_and_loss(model, loader, device, criterion):
    model.eval()
    correct = 0
    total_loss = 0.0
    total_real_samples = len(loader.dataset)

    for images, labels in tqdm(loader, desc="Validation"):
        images, labels = images.to(device), labels.to(device).float()
        outputs, _ = model(images)
        loss = criterion(outputs.squeeze(1), labels)
        total_loss += loss.item() * images.size(0)
        pred = (outputs.squeeze(1) > 0).long()
        correct += pred.eq(labels.long()).sum().item()

    acc = 100. * correct / total_real_samples
    avg_loss = total_loss / total_real_samples
    return acc, avg_loss


# ================== TRAINING (single-process; use original DDP code for training) ==================
def train_hesitant_fuzzy(ensemble_model, train_loader, val_loader, num_epochs, lr,
                        device, save_dir, model_names):
    os.makedirs(save_dir, exist_ok=True)
    hesitant_net = ensemble_model.hesitant_fuzzy
    optimizer = torch.optim.AdamW(hesitant_net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.BCEWithLogitsLoss()
    best_val_acc = 0.0

    total_real_samples = len(train_loader.dataset)
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    epoch_times, train_times, val_times = [], [], []
    total_sw = Stopwatch(device).start()

    print("="*70)
    print("Training Fuzzy Hesitant Network")
    print("="*70)
    print(f"Trainable params: {sum(p.numel() for p in hesitant_net.parameters()):,}")
    print(f"Epochs: {num_epochs} | Initial LR: {lr}")
    print(f"Total real training samples: {total_real_samples:,}\n")

    for epoch in range(num_epochs):
        epoch_sw = Stopwatch(device).start()
        ensemble_model.train()
        train_loss = 0.0
        train_correct = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device).float()
            optimizer.zero_grad()
            outputs, weights, memberships, _ = ensemble_model(images, return_details=True)
            loss = criterion(outputs.squeeze(1), labels)
            loss.backward()
            optimizer.step()

            bs = images.size(0)
            train_loss += loss.item() * bs
            pred = (outputs.squeeze(1) > 0).long()
            train_correct += pred.eq(labels.long()).sum().item()

        t_train = epoch_sw.stop()
        train_loss = train_loss / total_real_samples
        train_acc = 100. * train_correct / total_real_samples

        val_sw = Stopwatch(device).start()
        val_acc, val_loss = evaluate_accuracy_and_loss(ensemble_model, val_loader, device, criterion)
        t_val = val_sw.stop()
        t_epoch = epoch_sw.stop()
        epoch_times.append(t_epoch); train_times.append(t_train); val_times.append(t_val)
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        print(f"\nEpoch {epoch+1}/{num_epochs}: Train Loss={train_loss:.4f}, Acc={train_acc:.2f}% | "
              f"Val Loss={val_loss:.4f}, Acc={val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(save_dir, 'best_hesitant_fuzzy.pt')
            torch.save({'hesitant_state_dict': hesitant_net.state_dict()}, save_path)
            print(f"✓ Best model saved → {val_acc:.2f}%")

    total_time = total_sw.stop()
    timing = summarize_training_times(epoch_times, train_times, val_times, total_time)
    print(f"Total training time: {total_time/60:.2f} min")

    # Training curves
    plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, num_epochs+1), history['train_loss'], label='train')
    plt.plot(range(1, num_epochs+1), history['val_loss'], label='validation')
    plt.title('Loss'); plt.xlabel('Epoch'); plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.7); plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(range(1, num_epochs+1), history['train_acc'], label='train')
    plt.plot(range(1, num_epochs+1), history['val_acc'], label='validation')
    plt.title('Accuracy'); plt.xlabel('Epoch'); plt.ylabel('Accuracy (%)')
    plt.grid(True, linestyle='--', alpha=0.7); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()

    return best_val_acc, timing


# ================== MAIN ==================
def main():
    parser = argparse.ArgumentParser(description="Fuzzy Hesitant Ensemble (DDP-ready)")
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['wild','artiface','hard_fake_real','deepfake_lab','uadfV',
                                 'custom_genai','custom_genai_v2','real_fake_dataset','20k'])
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--model_paths', type=str, nargs='+', required=True)
    parser.add_argument('--model_names', type=str, nargs='+', required=True)
    parser.add_argument('--save_dir', type=str, default='./output')
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--skip_training', action='store_true')
    parser.add_argument('--hesitant_ckpt', type=str, default=None)

    parser.add_argument('--num_memberships', type=int, default=3)
    parser.add_argument('--cum_weight_threshold', type=float, default=0.9)
    parser.add_argument('--hesitancy_threshold', type=float, default=0.2)

    parser.add_argument('--num_grad_cam_samples', type=int, default=5)
    parser.add_argument('--num_lime_samples', type=int, default=5)

    args = parser.parse_args()

    if len(args.model_names) != len(args.model_paths):
        raise ValueError("Number of model_names must match model_paths")

    # --- Distributed setup ---
    rank, local_rank, world_size, is_dist = setup_distributed()
    device = torch.device(f'cuda:{local_rank}') if torch.cuda.is_available() else torch.device('cpu')

    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    if is_main_process(rank):
        print("="*70)
        print(f"OPTIMIZED FUZZY HESITANT ENSEMBLE TRAINING")
        print(f"Device: {device} | Rank {rank}/{world_size} | Seed: {args.seed}")
        print("="*70)
        print(f"Dataset: {args.dataset}")
        print(f"Data dir: {args.data_dir}")
        print(f"Batch size: {args.batch_size}")
        print("="*70 + "\n")

    # --- Normalization constants ---
    DEFAULT_MEANS = [(0.5207, 0.4258, 0.3806), (0.4460, 0.3622, 0.3416), (0.4668, 0.3816, 0.3414)]
    DEFAULT_STDS  = [(0.2490, 0.2239, 0.2212), (0.2057, 0.1849, 0.1761), (0.2410, 0.2161, 0.2081)]

    num_models = len(args.model_paths)
    if num_models > len(DEFAULT_MEANS):
        MEANS = DEFAULT_MEANS + [DEFAULT_MEANS[-1]] * (num_models - len(DEFAULT_MEANS))
        STDS  = DEFAULT_STDS  + [DEFAULT_STDS[-1]]  * (num_models - len(DEFAULT_STDS))
    else:
        MEANS = DEFAULT_MEANS[:num_models]
        STDS  = DEFAULT_STDS[:num_models]

    base_models = load_pruned_models(args.model_paths, device)
    MODEL_NAMES = args.model_names[:len(base_models)]

    ensemble = FuzzyHesitantEnsemble(
        base_models, MEANS, STDS,
        num_memberships=args.num_memberships,
        freeze_models=True,
        cum_weight_threshold=args.cum_weight_threshold,
        hesitancy_threshold=args.hesitancy_threshold
    ).to(device)

    if is_main_process(rank):
        trainable = sum(p.numel() for p in ensemble.parameters() if p.requires_grad)
        total = sum(p.numel() for p in ensemble.parameters())
        print(f"Total params: {total:,} | Trainable: {trainable:,} | Frozen: {total-trainable:,}\n")

    # is_distributed=True → wild test_dataset becomes TransformSubset (has .indices)
    train_loader, val_loader, test_loader = create_dataloaders(
        args.data_dir, args.batch_size, dataset_type=args.dataset,
        is_distributed=True, seed=args.seed, is_main=is_main_process(rank))

    # --- Individual model accuracy (distributed) ---
    if is_main_process(rank):
        print("\n" + "="*70)
        print("INDIVIDUAL MODEL PERFORMANCE")
        print("="*70)

    individual_accs = []
    for i, model in enumerate(base_models):
        acc = evaluate_single_model_exact(
            model, test_loader, device, f"Model {i+1} ({MODEL_NAMES[i]})",
            MEANS[i], STDS[i])
        individual_accs.append(acc)

    best_single = max(individual_accs)
    best_idx = individual_accs.index(best_single)
    if is_main_process(rank):
        print(f"\nBest Single: Model {best_idx+1} ({MODEL_NAMES[best_idx]}) → {best_single:.2f}%")
        print("="*70)

    # --- Training (only if not skipped) ---
    if not args.skip_training:
        # Note: For DDP training, use the original DDP-aware training code.
        # This single-process train_hesitant_fuzzy is intended for --skip_training use.
        best_val_acc, train_timing = train_hesitant_fuzzy(
            ensemble, train_loader, val_loader,
            args.epochs, args.lr, device, args.save_dir, MODEL_NAMES)
    else:
        if is_main_process(rank):
            print("\n⏭️  Skipping training (--skip_training flag set)")
        best_val_acc = 0.0

    # --- Load checkpoint (both ranks must have same weights) ---
    if args.hesitant_ckpt is not None:
        ckpt_path = args.hesitant_ckpt
    else:
        ckpt_path = os.path.join(args.save_dir, 'best_hesitant_fuzzy.pt')

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        ensemble.hesitant_fuzzy.load_state_dict(ckpt['hesitant_state_dict'])
        if is_main_process(rank):
            print(f"✅ Best model loaded from: {ckpt_path}\n")
    else:
        if args.skip_training:
            raise FileNotFoundError(
                f"--skip_training set but checkpoint not found: {ckpt_path}\n"
                f"  -> Provide it via --hesitant_ckpt <path> or set --save_dir correctly."
            )

    # Barrier so both ranks start eval together
    if is_dist and dist.is_initialized():
        dist.barrier()

    if is_main_process(rank):
        print("\n" + "="*70)
        print("FINAL ENSEMBLE EVALUATION")
        print("="*70)

    # --- Distributed final evaluation (rank 0 merges and saves) ---
    final_acc, y_true, y_scores = final_evaluation_unified(
        ensemble, test_loader, device, args.save_dir, MODEL_NAMES, args)

    if is_main_process(rank):
        print("\n" + "="*70)
        print("FINAL COMPARISON")
        print("="*70)
        print(f"Best Single Model: {best_single:.2f}%")
        print(f"Ensemble Accuracy: {final_acc:.2f}%")
        print(f"Improvement: {final_acc - best_single:+.2f}%")
        print("="*70)

        final_results = {
            'seed': args.seed,
            'method': 'Fuzzy_Hesitant',
            'best_single_model': {'name': MODEL_NAMES[best_idx], 'accuracy': float(best_single)},
            'ensemble': {'test_accuracy': float(final_acc)},
            'improvement': float(final_acc - best_single),
        }
        with open(os.path.join(args.save_dir, 'final_results.json'), 'w') as f:
            json.dump(final_results, f, indent=4)

        torch.save({
            'ensemble_state_dict': ensemble.state_dict(),
            'model_names': MODEL_NAMES,
            'means': MEANS,
            'stds': STDS,
            'seed': args.seed,
        }, os.path.join(args.save_dir, 'final_ensemble_model.pt'))

    cleanup_distributed(is_dist)


if __name__ == "__main__":
    main()
