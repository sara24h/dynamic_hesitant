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
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, pearsonr
from membership_collapse_analysis import MembershipCollapseMonitor

#from metrics_utils import plot_roc_and_f1
from old_dataset_utils import (
    UADFVDataset, CustomGenAIDataset, NewGenAIDataset,
    create_dataloaders, get_sample_info
)
from visualization_utils import generate_visualizations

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

# ================== DEVICE SETUP (Single GPU) ==================
def setup_device():
    """تنظیم دستگاه روی یک GPU واحد"""
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
        torch.cuda.set_device(0)
        print(f"Using single GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("WARNING: CUDA not available, using CPU")
    return device

# ================== UNIFIED FINAL EVALUATION ==================
import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from relevance_analysis import analyse

def relevance_eval_on_loader(model, loader, device, save_dir, model_names, args, tag):
    """استخراج O، h، y از یک dataloader و اجرای Shapley analysis."""
    model.eval()
    O_all, h_all, y_all = [], [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc=f"Extract ({tag})"):
            images = images.to(device)
            labels = labels.to(device)
            _, _, memberships, _ = model(images, return_details=True)
            logits = []
            for j in range(model.num_models):
                x_n = model.normalizations(images, j)
                o = model.models[j](x_n)
                if isinstance(o, (tuple, list)):
                    o = o[0]
                logits.append(o.reshape(-1))
            O_all.append(torch.stack(logits, dim=1).cpu().numpy())
            h_all.append(memberships.cpu().numpy())
            y_all.append(labels.cpu().numpy())

    npz_path = os.path.join(save_dir, f"{args.dataset}_seed{args.seed}_{tag}.npz")
    np.savez(npz_path,
             O=np.concatenate(O_all),
             h=np.concatenate(h_all),
             y=np.concatenate(y_all).astype(float),
             alpha=model.hesitant_fuzzy.aggregation_weights.detach().cpu().numpy(),
             tau=model.hesitancy_threshold,
             T=model.cum_weight_threshold)

    results = {k: float(v) for k, v in analyse(npz_path).items()}
    print(f"\n=== RELEVANCE ANALYSIS ({tag.upper()} SET) ===")
    for key, value in results.items():
        print(f"{key:48s} {value:.4f}")
    with open(npz_path.replace(".npz", "_relevance.json"), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    return results

def final_evaluation_unified(model, test_loader, device, save_dir, model_names, args):
    """Test-set evaluation + membership-vs-contribution analysis (see relevance_analysis.py)."""
    from old_dataset_utils import get_sample_info
    from visualization_utils import generate_visualizations

    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    ds = test_loader.dataset

    y_true, y_score, y_pred = [], [], []
    O_all, h_all, w_all, lines = [], [], [], []

    with torch.no_grad():
        for i in tqdm(range(len(ds)), desc="Final Eval"):
            image, label = ds[i]
            image = image.unsqueeze(0).to(device)
            label = int(label)

            name = f"sample_{i:06d}"
            try:   # file name is only used in the log
                path, _ = get_sample_info(ds.dataset, ds.indices[i])
                name = os.path.basename(str(path))
            except Exception:
                pass

            output, weights, memberships, _ = model(image, return_details=True)
            prob = torch.sigmoid(output.reshape(-1)[0]).item()
            pred = int(prob > 0.5)

            logits = []                      # ALL experts, also the unselected ones
            for j, expert in enumerate(model.models):
                out = expert(model.normalizations(image, j))
                if isinstance(out, (tuple, list)):
                    out = out[0]
                logits.append(out.reshape(-1)[0])

            y_true.append(label)
            y_score.append(prob)
            y_pred.append(pred)
            O_all.append(torch.stack(logits).cpu().numpy())
            h_all.append(memberships[0].cpu().numpy())
            w_all.append(weights.reshape(-1).cpu().numpy())
            lines.append(f"{i+1:<10} {name[:55]:<60} {label:<10} {pred:<10} "
                         f"{'Yes' if pred == label else 'No':<10}")

    y_true, y_score, y_pred = np.array(y_true), np.array(y_score), np.array(y_pred)
    total = len(y_true)

    # ---------- Standard metrics (Real=1, Fake=0) ----------
    TP = int(((y_true == 1) & (y_pred == 1)).sum())
    TN = int(((y_true == 0) & (y_pred == 0)).sum())
    FP = int(((y_true == 0) & (y_pred == 1)).sum())
    FN = int(((y_true == 1) & (y_pred == 0)).sum())
    div = lambda a, b: a / b if b else 0.0
    p_real, r_real = div(TP, TP + FP), div(TP, TP + FN)
    p_fake, r_fake = div(TN, TN + FN), div(TN, TN + FP)
    f_real = div(2 * p_real * r_real, p_real + r_real)
    f_fake = div(2 * p_fake * r_fake, p_fake + r_fake)
    acc = 100.0 * (TP + TN) / total
    bal = 100.0 * (r_real + r_fake) / 2
    macro_f1 = (f_real + f_fake) / 2

    summary = [f"Accuracy: {acc:.2f}% | Bal Acc: {bal:.2f}% | Macro-F1: {macro_f1:.4f}",
               f"Fake (0): P={p_fake:.4f}, R={r_fake:.4f}, F1={f_fake:.4f}",
               f"Real (1): P={p_real:.4f}, R={r_real:.4f}, F1={f_real:.4f}",
               f"Correct: {TP + TN}/{total}"]
    print("\n" + "\n".join(summary))

    # ---------- Confusion matrix ----------
    plt.figure(figsize=(8, 6))
    sns.heatmap(np.array([[TN, FP], [FN, TP]]), annot=True, fmt='d', cmap='Blues',
                xticklabels=['Predicted Fake', 'Predicted Real'],
                yticklabels=['Actual Fake', 'Actual Real'], annot_kws={"size": 16})
    plt.title(f"Confusion Matrix\n{summary[0]}", fontsize=13, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # ---------- Logs, ROC data, activation statistics ----------
    header = f"{'ID':<10} {'Filename':<60} {'True':<10} {'Pred':<10} {'Correct':<10}"
    with open(os.path.join(save_dir, 'prediction_log.txt'), 'w', encoding='utf-8') as f:
        f.write("\n".join(summary + ["", header, "-" * 100] + lines))

    with open(os.path.join(save_dir, 'roc_data_test.json'), 'w', encoding='utf-8') as f:
        json.dump({"metadata": {"seed": args.seed, "dataset": args.dataset, "num_samples": total,
                                "positive_count": int(y_true.sum()),
                                "negative_count": int(total - y_true.sum())},
                   "y_true": y_true.tolist(), "y_score": y_score.tolist(),
                   "y_pred": y_pred.tolist()}, f, indent=2)
    np.savetxt(os.path.join(save_dir, 'roc_data_test.txt'),
               np.column_stack([y_true, y_score, y_pred]), fmt=['%d', '%.8f', '%d'],
               delimiter='\t', header='y_true\ty_score\ty_pred', comments='')

    w = np.array(w_all)
    active = w > 1e-8
    n_active = active.sum(axis=1)
    per_name = lambda v: {m: float(x) for m, x in zip(model_names, v)}
    with open(os.path.join(save_dir, 'model_activation_stats.json'), 'w', encoding='utf-8') as f:
        json.dump({"activation_rates_pct": per_name(active.mean(axis=0) * 100),
                   "average_weights": per_name(w.mean(axis=0)),
                   "max_weights": per_name(w.max(axis=0)),
                   "active_per_sample_stats": {"min": int(n_active.min()), "max": int(n_active.max()),
                                               "mean": float(n_active.mean()),
                                               "median": float(np.median(n_active))},
                   "per_sample_weights": w.tolist()}, f, indent=2)

    # ---------- Reviewer analysis: memberships vs. contribution ----------
    npz_path = os.path.join(save_dir, f"{args.dataset}_seed{args.seed}.npz")
    np.savez(npz_path, O=np.array(O_all), h=np.array(h_all), y=y_true,
             alpha=model.hesitant_fuzzy.aggregation_weights.detach().cpu().numpy(),
             tau=model.hesitancy_threshold, T=model.cum_weight_threshold)

    results = {k: float(v) for k, v in analyse(npz_path).items()}
    print("\n=== RELEVANCE ANALYSIS (M1, M2, M3 = " + ", ".join(model_names) + ") ===")
    for key, value in results.items():
        print(f"{key:48s} {value:.4f}")
    if abs(results["CHECK HFDE accuracy (must match your code)"] - acc / 100) > 1.5 / total:
        print("WARNING: accuracy mismatch -> do NOT use these results")
    with open(npz_path.replace(".npz", "_relevance.json"), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    generate_visualizations(model, test_loader, device, os.path.join(save_dir, "visualizations"),
                            model_names, args.num_grad_cam_samples, args.num_lime_samples,
                            args.dataset, is_main=True)

    return acc, y_true, y_score

# ================== MODEL CLASSES ==================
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
    def __init__(self, models: List[nn.Module], means: List[Tuple[float]],
                 stds: List[Tuple[float]], num_memberships: int = 3, freeze_models: bool = True,
                 cum_weight_threshold: float = 0.9, hesitancy_threshold: float = 0.2):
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

    def _compute_mask_vectorized(self, final_weights: torch.Tensor, avg_hesitancy: torch.Tensor):
        batch_size = final_weights.size(0)
        sorted_weights, sorted_indices = torch.sort(final_weights, dim=1, descending=True)
        cum_weights = torch.cumsum(sorted_weights, dim=1)
        mask = (cum_weights <= self.cum_weight_threshold).float()
        mask[:, 0] = 1.0
        high_hesitancy_mask = (avg_hesitancy > self.hesitancy_threshold).unsqueeze(1)
        mask = torch.where(high_hesitancy_mask, torch.ones_like(mask), mask)
        final_mask = torch.zeros_like(final_weights)
        final_mask.scatter_(1, sorted_indices, mask)
        return final_mask

    def forward(self, x: torch.Tensor, return_details: bool = False):
        final_weights, all_memberships = self.hesitant_fuzzy(x)
        hesitancy = all_memberships.var(dim=2, unbiased=False)
        avg_hesitancy = hesitancy.mean(dim=1)
        mask = self._compute_mask_vectorized(final_weights, avg_hesitancy)
        final_weights = final_weights * mask
        final_weights = final_weights / (final_weights.sum(dim=1, keepdim=True) + 1e-8)

        outputs = torch.zeros(x.size(0), self.num_models, 1, device=x.device)

        for i in range(self.num_models):
            idx = (final_weights[:, i] > 0)      
            if not idx.any():
                continue
            x_sub = x[idx]                     
            x_n = self.normalizations(x_sub, i)
            with torch.no_grad():
                out_i = self.models[i](x_n)
                if isinstance(out_i, (tuple, list)):
                    out_i = out_i[0]
            outputs[idx, i] = out_i

        final_output = (outputs * final_weights.unsqueeze(-1)).sum(dim=1)
        if return_details:
            return final_output, final_weights, all_memberships, outputs
        return final_output, final_weights


# ================== MODEL LOADING ==================
def load_pruned_models(model_paths: List[str], device: torch.device) -> List[nn.Module]:
    try:
        from model.ResNet_pruned import ResNet_50_pruned_hardfakevsreal
    except ImportError:
        raise ImportError("Cannot import ResNet_50_pruned_hardfakevsreal")

    models = []
    print(f"Loading {len(model_paths)} pruned models...")
    for i, path in enumerate(model_paths):
        if not os.path.exists(path):
            print(f" [WARNING] File not found: {path}")
            continue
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


# ================== EVALUATION FUNCTIONS ==================
@torch.no_grad()
def evaluate_single_model_exact(model: nn.Module, loader: DataLoader, device: torch.DeviceObjType,
                                name: str, mean: Tuple[float, float, float],
                                std: Tuple[float, float, float]) -> float:
    model.eval()
    normalizer = MultiModelNormalization([mean], [std]).to(device)
    correct = 0
    total = 0
    
    for images, labels in tqdm(loader, desc=f"Evaluating {name}"):
        images, labels = images.to(device), labels.to(device).float()
        images = normalizer(images, 0)
        out = model(images)
        if isinstance(out, (tuple, list)): out = out[0]
        pred = (out.squeeze(1) > 0).long()
        correct += pred.eq(labels.long()).sum().item()
        total += labels.size(0)
        
    acc = 100. * correct / total
    print(f" {name}: {acc:.2f}%")
    return acc


@torch.no_grad()
def evaluate_accuracy_and_loss(model, loader, device, criterion):
    model.eval()
    correct = 0
    total_loss = 0.0
    total_samples = len(loader.dataset)
    num_models = model.num_models

    sum_per_model_hesitancy = torch.zeros(num_models, device=device)
    sum_active_models       = torch.zeros(num_models, device=device)
    sum_cumsum_used         = 0
    active_counts_all       = []

    for images, labels in tqdm(loader, desc="Validation"):
        images, labels = images.to(device), labels.to(device).float()
        outputs, weights, memberships, _ = model(images, return_details=True)

        loss = criterion(outputs.squeeze(1), labels)
        total_loss += loss.item() * images.size(0)
        pred = (outputs.squeeze(1) > 0).long()
        correct += pred.eq(labels.long()).sum().item()

        per_model_hes = memberships.var(dim=2, unbiased=False)
        sum_per_model_hesitancy += per_model_hes.sum(dim=0)

        active_mask = (weights > 1e-4).float()
        num_active_per_sample = active_mask.sum(dim=1)
        active_counts_all.append(num_active_per_sample.cpu())
        sum_cumsum_used += (num_active_per_sample < num_models).sum().item()
        sum_active_models += active_mask.sum(dim=0)

    acc      = 100.0 * correct / total_samples
    avg_loss = total_loss / total_samples

    per_model_hes_avg     = (sum_per_model_hesitancy / total_samples).cpu().tolist()
    overall_hes_avg       = (sum_per_model_hesitancy / total_samples).mean().item()
    cumsum_used_pct       = 100.0 * sum_cumsum_used / total_samples
    per_model_active_pct  = (100.0 * sum_active_models / total_samples).cpu().tolist()

    ac = torch.cat(active_counts_all).long()
    mean_active = ac.float().mean().item()

    dist_counts = {}
    dist_pcts   = {}
    for k in range(1, num_models + 1):
        if k < num_models:
            cnt = (ac == k).sum().item()
        else:
            cnt = (ac >= k).sum().item()
        dist_counts[k] = cnt
        dist_pcts[k]   = 100.0 * cnt / total_samples

    pct_1_model = dist_pcts.get(1, 0.0)

    stats = {
        "per_model_hesitancy":  per_model_hes_avg,
        "overall_hesitancy":    overall_hes_avg,
        "cumsum_used_pct":      cumsum_used_pct,
        "per_model_active_pct": per_model_active_pct,
        "mean_active":          mean_active,
        "dist_counts":          dist_counts,
        "dist_pcts":            dist_pcts,
        "pct_1_model":          pct_1_model,
    }
    return acc, avg_loss, stats


# ================== TRAINING (Single GPU, بدون زمان‌سنجی) ==================
def train_hesitant_fuzzy(ensemble_model, train_loader, val_loader, num_epochs, lr,
                        device, save_dir, model_names, collapse_monitor=None):
    os.makedirs(save_dir, exist_ok=True)
    hesitant_net = ensemble_model.hesitant_fuzzy
    optimizer = torch.optim.AdamW(hesitant_net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.BCEWithLogitsLoss()
    best_val_acc = 0.0

    total_train_samples = len(train_loader.dataset)

    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }

    print("="*70)
    print("Training Fuzzy Hesitant Network (Single GPU)")
    print("="*70)
    print(f"Trainable params: {sum(p.numel() for p in hesitant_net.parameters()):,}")
    print(f"Epochs: {num_epochs} | Initial LR: {lr}")
    print(f"Hesitant memberships per model: {hesitant_net.num_memberships}")
    print(f"Number of models: {len(model_names)}")
    print(f"Total training samples: {total_train_samples:,}")
    print(f"Validation samples: {len(val_loader.dataset):,}")
    print("(all routing statistics below are computed on VALIDATION)\n")

    for epoch in range(num_epochs):
        ensemble_model.train()

        train_loss = 0.0
        train_correct = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device).float()
            optimizer.zero_grad()

            outputs, _, _, _ = ensemble_model(images, return_details=True)
            loss = criterion(outputs.squeeze(1), labels)
            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            train_loss += loss.item() * batch_size
            pred = (outputs.squeeze(1) > 0).long()
            train_correct += pred.eq(labels.long()).sum().item()

        train_loss = train_loss / total_train_samples
        train_acc  = 100. * train_correct / total_train_samples

        val_acc, val_loss, vstats = evaluate_accuracy_and_loss(
            ensemble_model, val_loader, device, criterion)
        scheduler.step()
        if collapse_monitor is not None:
            collapse_monitor.record(epoch + 1, ensemble_model, val_loader, device)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"{'='*70}")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | LR: {optimizer.param_groups[0]['lr']:.6f}")

        print(f"\n{'Hesitancy (Variance) per Model:':^70}")
        print(f"{'-'*70}")
        for i, name in enumerate(model_names):
            print(f"  {i+1:2d}. {name:<30}: {vstats['per_model_hesitancy'][i]:.6f}")
        print(f"{'-'*70}")
        print(f"  {'Overall Mean Hesitancy:':<30}  {vstats['overall_hesitancy']:.6f}")

        print(f"\n{'Cumulative Weight Threshold (Cumsum) Analysis:':^70}")
        print(f"{'-'*70}")
        print(f"  {'Cumsum activated in:':<30}  {vstats['cumsum_used_pct']:.2f}% of samples")
        if vstats['cumsum_used_pct'] > 50:
            print(f"  {'Status:':<30}  ✓ Efficient")
        elif vstats['cumsum_used_pct'] > 20:
            print(f"  {'Status:':<30}  ≈ Moderate")
        else:
            print(f"  {'Status:':<30}  ✗ Low efficiency")
        print(f"  {'All models used in:':<30}  {100 - vstats['cumsum_used_pct']:.2f}% of samples")

        print(f"\n{'Active Models per Sample (Validation):':^70}")
        print(f"{'-'*70}")
        print(f"  {'Mean active models:':<30}  {vstats['mean_active']:.2f}")
        print(f"  {'Distribution of active count:':<30}")
        for k in sorted(vstats['dist_counts'].keys()):
            cnt = vstats['dist_counts'][k]
            pct = vstats['dist_pcts'][k]
            bar = '█' * int(pct / 2)
            print(f"    {k} model(s): {cnt:6d} samples ({pct:6.2f}%) {bar}")
        print(f"  {'Only 1 active model:':<30}  {vstats['pct_1_model']:.2f}% of samples")

        print(f"\n{'Model Activation Frequency:':^70}")
        print(f"{'-'*70}")
        for i, name in enumerate(model_names):
            activation_pct = vstats['per_model_active_pct'][i]
            bar_length = int(activation_pct / 2)
            bar = '█' * bar_length
            print(f"  {i+1:2d}. {name:<30}: {activation_pct:5.1f}% {bar}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(save_dir, 'best_hesitant_fuzzy.pt')
            torch.save({
                'hesitant_state_dict': hesitant_net.state_dict(),
                'best_val_acc': val_acc,
                'best_val_loss': val_loss,
                'best_epoch': epoch + 1,
                'val_routing_stats': vstats,
                'T': ensemble_model.cum_weight_threshold,
                'H': ensemble_model.hesitancy_threshold,
            }, save_path)
            print(f"\n✓ Best model saved → {val_acc:.2f}%")

        print()

    # ================== رسم نمودارهای Loss و Accuracy ==================
    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    plt.plot(range(1, num_epochs + 1), history['train_loss'], label='train', color='blue', linewidth=2)
    plt.plot(range(1, num_epochs + 1), history['val_loss'], label='validation', color='orange', linewidth=2)
    plt.title('Loss', fontsize=16)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)

    plt.subplot(1, 2, 2)
    plt.plot(range(1, num_epochs + 1), history['train_acc'], label='train', color='blue', linewidth=2)
    plt.plot(range(1, num_epochs + 1), history['val_acc'], label='validation', color='orange', linewidth=2)
    plt.title('Accuracy', fontsize=16)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)

    plt.tight_layout()
    curves_path = os.path.join(save_dir, 'training_curves.png')
    plt.savefig(curves_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Training curves (Loss & Acc) saved to: {curves_path}")

    # ✅ دیگر timing برنمی‌گردد
    return best_val_acc


# ================== MAIN FUNCTION ==================
def main():
    parser = argparse.ArgumentParser(description="Optimized Fuzzy Hesitant Ensemble Training (Single GPU)")
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--dataset', type=str, required=True, choices=['wild','artiface', 'hard_fake_real', 'deepfake_lab', 'uadfV', 'custom_genai', 'custom_genai_v2', 'real_fake_dataset', '20k'])
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--model_paths', type=str, nargs='+', required=True)
    parser.add_argument('--model_names', type=str, nargs='+', required=True)
    parser.add_argument('--save_dir', type=str, default='./output')
    parser.add_argument('--seed', type=int, default=42)
    
    parser.add_argument('--num_memberships', type=int, default=3)
    parser.add_argument('--cum_weight_threshold', type=float, default=0.9)
    parser.add_argument('--hesitancy_threshold', type=float, default=0.2)
    parser.add_argument('--analyze_train', action='store_true',
                    help="همچنین relevance analysis روی train set")
    parser.add_argument('--num_grad_cam_samples', type=int, default=5)
    parser.add_argument('--num_lime_samples', type=int, default=5)
    
    args = parser.parse_args()

    if len(args.model_names) != len(args.model_paths):
        raise ValueError("Number of model_names must match model_paths")

    set_seed(args.seed)
    
    device = setup_device()

    print("="*70)
    print(f"OPTIMIZED FUZZY HESITANT ENSEMBLE TRAINING")
    print(f"Single GPU Mode | Seed: {args.seed}")
    print("="*70)
    print(f"Dataset: {args.dataset}")
    print(f"Data directory: {args.data_dir}")
    print(f"Batch size: {args.batch_size}")
    print(f"Models: {len(args.model_paths)}")
    print("="*70 + "\n")

    DEFAULT_MEANS = [(0.5207, 0.4258, 0.3806), (0.4460, 0.3622, 0.3416), (0.4668, 0.3816, 0.3414)]
    DEFAULT_STDS = [(0.2490, 0.2239, 0.2212), (0.2057, 0.1849, 0.1761), (0.2410, 0.2161, 0.2081)]
    
    num_models = len(args.model_paths)
    if num_models > len(DEFAULT_MEANS):
        MEANS = DEFAULT_MEANS + [DEFAULT_MEANS[-1]] * (num_models - len(DEFAULT_MEANS))
        STDS = DEFAULT_STDS + [DEFAULT_STDS[-1]] * (num_models - len(DEFAULT_STDS))
    else:
        MEANS = DEFAULT_MEANS[:num_models]
        STDS = DEFAULT_STDS[:num_models]

    base_models = load_pruned_models(args.model_paths, device)
    MODEL_NAMES = args.model_names[:len(base_models)]

    ensemble = FuzzyHesitantEnsemble(
        base_models, MEANS, STDS,
        num_memberships=args.num_memberships, 
        freeze_models=True,
        cum_weight_threshold=args.cum_weight_threshold,
        hesitancy_threshold=args.hesitancy_threshold
    ).to(device)

    trainable = sum(p.numel() for p in ensemble.parameters() if p.requires_grad)
    total = sum(p.numel() for p in ensemble.parameters())
    print(f"Total params: {total:,} | Trainable: {trainable:,} | Frozen: {total-trainable:,}\n")

    train_loader, val_loader, test_loader = create_dataloaders(
        args.data_dir, args.batch_size, dataset_type=args.dataset,
        is_distributed=False, seed=args.seed, is_main=True)

    print("\n" + "="*70)
    print("INDIVIDUAL MODEL PERFORMANCE (Before Training)")
    print("="*70)

    individual_accs = []
    for i, model in enumerate(base_models):
        acc = evaluate_single_model_exact(model, test_loader, device, 
                                          f"Model {i+1} ({MODEL_NAMES[i]})", 
                                          MEANS[i], STDS[i])
        individual_accs.append(acc)

    best_single = max(individual_accs)
    best_idx = individual_accs.index(best_single)
    print(f"\nBest Single: Model {best_idx+1} ({MODEL_NAMES[best_idx]}) → {best_single:.2f}%")
    print("="*70)

        # --- ADDITIVE: membership collapse monitor (reviewer request) ---
    collapse_save_dir = os.path.join(args.save_dir, "collapse_analysis")
    collapse_monitor = MembershipCollapseMonitor(
        save_dir=collapse_save_dir,
        dataset_name=args.dataset,
        num_models=ensemble.num_models,
        num_memberships=args.num_memberships,
        record_every=1,
        lite_interval=(10 if args.epochs > 50 else None),
    )
    
    best_val_acc = train_hesitant_fuzzy(
        ensemble, train_loader, val_loader,
        args.epochs, args.lr, device, args.save_dir, MODEL_NAMES,
        collapse_monitor=collapse_monitor,)

    # --- ADDITIVE: save plots and LaTeX tables after training ---
    collapse_monitor.save()
    collapse_monitor.plot_evolution()
    collapse_monitor.plot_violin(ensemble, val_loader, device)
    collapse_monitor.export_latex(
        out_tex=os.path.join(collapse_save_dir,
                             f"{args.dataset}_membership_tables.tex")
    )

    ckpt_path = os.path.join(args.save_dir, 'best_hesitant_fuzzy.pt')
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        ensemble.hesitant_fuzzy.load_state_dict(ckpt['hesitant_state_dict'])
        if args.analyze_train:
            relevance_eval_on_loader(ensemble, train_loader, device,
                                      args.save_dir, MODEL_NAMES, args, "train")
            relevance_eval_on_loader(ensemble, test_loader, device,
                                      args.save_dir, MODEL_NAMES, args, "test")
        print("Best model loaded.\n")

        if 'val_routing_stats' in ckpt:
            vs = ckpt['val_routing_stats']
            print("="*70)
            print(f"BEST EPOCH VALIDATION STATS  (T={ckpt['T']}, H={ckpt['H']})")
            print(f"  Best epoch: {ckpt['best_epoch']} | Val Acc: {ckpt['best_val_acc']:.2f}% "
                  f"| Val Loss: {ckpt['best_val_loss']:.4f}")
            print(f"  Mean active models: {vs['mean_active']:.2f}")
            print(f"  Distribution of active count:")
            for k in sorted(vs['dist_counts'].keys()):
                print(f"    {k} model(s): {vs['dist_counts'][k]:6d} samples "
                      f"({vs['dist_pcts'][k]:6.2f}%)")
            print(f"  Only 1 active model: {vs['pct_1_model']:.2f}%")
            print("="*70)

    print("\n" + "="*70)
    print("FINAL ENSEMBLE EVALUATION")
    print("="*70)

    # ✅ حذف benchmark_efficiency و print_headline

    final_acc, y_true, y_scores = final_evaluation_unified(
        ensemble, test_loader, device, args.save_dir, MODEL_NAMES, args
    )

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
        'improvement': float(final_acc - best_single)
    }
    with open(os.path.join(args.save_dir, 'final_results.json'), 'w') as f:
        json.dump(final_results, f, indent=4)

    torch.save({
        'ensemble_state_dict': ensemble.state_dict(),
        'model_names': MODEL_NAMES,
        'means': MEANS,
        'stds': STDS,
        'seed': args.seed
    }, os.path.join(args.save_dir, 'final_ensemble_model.pt'))


if __name__ == "__main__":
    main()
