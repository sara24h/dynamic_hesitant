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
def final_evaluation_unified(model, test_loader, device, save_dir, model_names, args):
    """Drop-in replacement for final_evaluation_unified.

    Computes the original test metrics plus per-model LOO and add-one (LOI)
    contribution analyses. All losses are computed from logits with BCEWithLogits.
    """
    import os
    import csv
    import json
    import math
    import numpy as np
    import torch
    import torch.nn as nn
    import matplotlib.pyplot as plt
    import seaborn as sns
    from tqdm import tqdm
    from scipy.stats import pearsonr, spearmanr

    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    num_models = int(model.num_models)
    if len(model_names) != num_models:
        raise ValueError(
            f"len(model_names)={len(model_names)} but model.num_models={num_models}."
        )

    test_dataset = test_loader.dataset
    num_samples = len(test_dataset)
    bce_none = nn.BCEWithLogitsLoss(reduction="none")
    activation_threshold = 1e-4

    # The same shared alpha coefficients used by HesitantFuzzyMembership.forward.
    with torch.no_grad():
        alpha = torch.softmax(model.hesitant_fuzzy.aggregation_weights, dim=0)

    # Per-sample arrays.
    y_true_all, y_score_all, y_pred_all = [], [], []
    weights_all, raw_scores_all, pre_routing_weights_all = [], [], []
    mean_memberships_all, memberships_all = [], []
    logits_all, loo_deltas_all, loi_deltas_all = [], [], []
    individual_correct_all, active_masks_all = [], []
    sample_rows = []
    prediction_lines = []

    TP = TN = FP = FN = 0
    max_reconstruction_error = 0.0

    print(f"\nRunning unified evaluation + relevance analysis on {num_samples} samples...")

    with torch.no_grad():
        for sample_idx in tqdm(range(num_samples), desc="Final Eval + LOO/LOI"):
            image, label = test_dataset[sample_idx]
            image = image.unsqueeze(0).to(device)
            label_int = int(label)
            label_t = torch.tensor([float(label_int)], dtype=torch.float32, device=device)

            # Preserve the dataset filename when the wrapper exposes indices.
            filename = f"sample_{sample_idx:06d}"
            try:
                if hasattr(test_dataset, "indices") and hasattr(test_dataset, "dataset"):
                    original_idx = test_dataset.indices[sample_idx]
                    source_path, _ = get_sample_info(test_dataset.dataset, original_idx)
                    filename = os.path.basename(str(source_path))
            except Exception:
                pass

            # Forward pass exactly as used by the original HFDE implementation.
            ensemble_logit, final_weights, memberships, individual_outputs = model(
                image, return_details=True
            )

            final_weights_1d = final_weights.reshape(-1).clone()
            memberships_2d = memberships[0]  # (num_models, num_memberships)

            # Reconstruct the model-level pre-routing score and softmax weights.
            # q_i = sum_k alpha_k h_ik; p_i = softmax_i(q_i).
            raw_scores = (memberships_2d * alpha.view(1, -1)).sum(dim=1)
            pre_routing_weights = torch.softmax(raw_scores, dim=0)

            active_mask = final_weights_1d > activation_threshold
            num_active = int(active_mask.sum().item())

            # The forward pass only evaluates selected models. Evaluate omitted
            # models here as well, because LOI requires their actual logits.
            # Active logits are reused from the original forward pass.
            all_logits = individual_outputs.reshape(num_models, -1)[:, 0].clone()
            for j in range(num_models):
                if not bool(active_mask[j].item()):
                    x_norm = model.normalizations(image, j)
                    out_j = model.models[j](x_norm)
                    if isinstance(out_j, (tuple, list)):
                        out_j = out_j[0]
                    all_logits[j] = out_j.reshape(-1)[0]

            # Verify that the returned ensemble logit is reproduced by its
            # selected base-model logits and final routing weights.
            reconstructed_logit = (final_weights_1d * all_logits).sum()
            original_logit = ensemble_logit.reshape(-1)[0]
            reconstruction_error = float(torch.abs(reconstructed_logit - original_logit).item())
            max_reconstruction_error = max(max_reconstruction_error, reconstruction_error)

            # Full ensemble loss and prediction.
            full_loss = float(bce_none(ensemble_logit.reshape(1), label_t).item())
            probability = float(torch.sigmoid(original_logit).item())
            prediction = int(probability > 0.5)

            # LOO: remove one currently active model and renormalize the
            # remaining selected weights. Undefined for a single-active sample.
            loo_deltas = np.full(num_models, np.nan, dtype=np.float64)
            loo_losses = np.full(num_models, np.nan, dtype=np.float64)
            individual_correct = np.asarray(
                [float((all_logits[j].item() > 0) == bool(label_int)) for j in range(num_models)],
                dtype=np.float64,
            )

            active_indices = torch.where(active_mask)[0]
            if num_active >= 2:
                for j_tensor in active_indices:
                    j = int(j_tensor.item())
                    loo_weights = final_weights_1d.clone()
                    loo_weights[j] = 0.0
                    denom = loo_weights.sum()
                    if float(denom.item()) <= 1e-12:
                        continue
                    loo_weights = loo_weights / denom
                    loo_logit = (loo_weights * all_logits).sum().reshape(1)
                    loo_loss = float(bce_none(loo_logit, label_t).item())
                    loo_losses[j] = loo_loss
                    loo_deltas[j] = loo_loss - full_loss
            elif num_active == 1:
                only_j = int(active_indices[0].item())
                individual_correct[only_j] = float((all_logits[only_j].item() > 0) == bool(label_int))

            # LOI / add-one: add each currently omitted model to the active set.
            # We use the original pre-routing softmax scores p_i and renormalize
            # over (currently active models + the candidate omitted model).
            # Positive delta_add means adding that model reduces BCE loss.
            loi_deltas = np.full(num_models, np.nan, dtype=np.float64)
            loi_losses = np.full(num_models, np.nan, dtype=np.float64)
            for j in range(num_models):
                if bool(active_mask[j].item()):
                    continue
                candidate_mask = active_mask.clone()
                candidate_mask[j] = True
                candidate_indices = torch.where(candidate_mask)[0]
                candidate_w = pre_routing_weights[candidate_indices]
                candidate_w = candidate_w / candidate_w.sum().clamp_min(1e-12)
                added_logit = (candidate_w * all_logits[candidate_indices]).sum().reshape(1)
                added_loss = float(bce_none(added_logit, label_t).item())
                loi_losses[j] = added_loss
                loi_deltas[j] = full_loss - added_loss

            # Save sample-level arrays.
            y_true_all.append(label_int)
            y_score_all.append(probability)
            y_pred_all.append(prediction)
            weights_all.append(final_weights_1d.cpu().numpy())
            raw_scores_all.append(raw_scores.cpu().numpy())
            pre_routing_weights_all.append(pre_routing_weights.cpu().numpy())
            mean_memberships_all.append(memberships_2d.mean(dim=1).cpu().numpy())
            memberships_all.append(memberships_2d.cpu().numpy())
            logits_all.append(all_logits.cpu().numpy())
            loo_deltas_all.append(loo_deltas)
            loi_deltas_all.append(loi_deltas)
            individual_correct_all.append(individual_correct)
            active_masks_all.append(active_mask.cpu().numpy())

            # Confusion matrix counters (class 1 = Real, class 0 = Fake).
            if label_int == 1:
                if prediction == 1:
                    TP += 1
                else:
                    FN += 1
            else:
                if prediction == 1:
                    FP += 1
                else:
                    TN += 1

            correct_str = "Yes" if prediction == label_int else "No"
            prediction_lines.append(
                f"{sample_idx + 1:<10} {filename[:55]:<60} {label_int:<10} "
                f"{prediction:<10} {correct_str:<10}"
            )

            # One CSV row per sample-model pair, including inactive candidates.
            for j, model_name in enumerate(model_names):
                sample_rows.append({
                    "sample_index": sample_idx,
                    "filename": filename,
                    "true_label": label_int,
                    "ensemble_logit": float(original_logit.item()),
                    "ensemble_probability": probability,
                    "ensemble_bce": full_loss,
                    "num_active_models": num_active,
                    "model_name": model_name,
                    "is_active": int(bool(active_mask[j].item())),
                    "mean_membership_hbar": float(mean_memberships_all[-1][j]),
                    "raw_membership_score_q": float(raw_scores_all[-1][j]),
                    "pre_routing_softmax_weight": float(pre_routing_weights_all[-1][j]),
                    "final_routing_weight": float(weights_all[-1][j]),
                    "individual_logit": float(all_logits[j].item()),
                    "individual_correct": (
                        int(individual_correct[j]) if np.isfinite(individual_correct[j]) else ""
                    ),
                    "loo_loss_without_model": (
                        float(loo_losses[j]) if np.isfinite(loo_losses[j]) else ""
                    ),
                    "loo_delta_loss_increase": (
                        float(loo_deltas[j]) if np.isfinite(loo_deltas[j]) else ""
                    ),
                    "loi_loss_after_adding_model": (
                        float(loi_losses[j]) if np.isfinite(loi_losses[j]) else ""
                    ),
                    "loi_delta_loss_reduction": (
                        float(loi_deltas[j]) if np.isfinite(loi_deltas[j]) else ""
                    ),
                    **{
                        f"membership_{k + 1}": float(memberships_2d[j, k].item())
                        for k in range(memberships_2d.shape[1])
                    },
                })

    # Convert accumulated values to arrays.
    y_true_np = np.asarray(y_true_all, dtype=np.int64)
    y_score_np = np.asarray(y_score_all, dtype=np.float64)
    y_pred_np = np.asarray(y_pred_all, dtype=np.int64)
    weights_np = np.asarray(weights_all, dtype=np.float64)
    raw_scores_np = np.asarray(raw_scores_all, dtype=np.float64)
    pre_weights_np = np.asarray(pre_routing_weights_all, dtype=np.float64)
    mean_memberships_np = np.asarray(mean_memberships_all, dtype=np.float64)
    memberships_np = np.asarray(memberships_all, dtype=np.float64)
    logits_np = np.asarray(logits_all, dtype=np.float64)
    loo_np = np.asarray(loo_deltas_all, dtype=np.float64)
    loi_np = np.asarray(loi_deltas_all, dtype=np.float64)
    individual_correct_np = np.asarray(individual_correct_all, dtype=np.float64)
    active_np = np.asarray(active_masks_all, dtype=bool)

    total_samples = len(y_true_np)
    if total_samples == 0:
        raise RuntimeError("No test samples were successfully evaluated.")

    # -------------------------- Original test metrics --------------------------
    correct_count = TP + TN
    acc = 100.0 * correct_count / total_samples
    precision_real = TP / (TP + FP) if (TP + FP) else 0.0
    recall_real = TP / (TP + FN) if (TP + FN) else 0.0
    f1_real = (
        2 * precision_real * recall_real / (precision_real + recall_real)
        if (precision_real + recall_real) else 0.0
    )
    precision_fake = TN / (TN + FN) if (TN + FN) else 0.0
    recall_fake = TN / (TN + FP) if (TN + FP) else 0.0
    f1_fake = (
        2 * precision_fake * recall_fake / (precision_fake + recall_fake)
        if (precision_fake + recall_fake) else 0.0
    )
    macro_precision = (precision_real + precision_fake) / 2
    macro_recall = (recall_real + recall_fake) / 2
    macro_f1 = (f1_real + f1_fake) / 2
    balanced_acc = 100.0 * macro_recall

    cm = np.array([[TN, FP], [FN, TP]], dtype=int)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Predicted Fake", "Predicted Real"],
        yticklabels=["Actual Fake", "Actual Real"], cbar=True,
        annot_kws={"size": 16},
    )
    plt.title(
        f"Confusion Matrix\nAccuracy: {acc:.2f}% | "
        f"Balanced Acc: {balanced_acc:.2f}% | Macro-F1: {macro_f1:.4f}",
        fontsize=13, fontweight="bold",
    )
    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(f"Accuracy          : {acc:.2f}%")
    print(f"Balanced Accuracy : {balanced_acc:.2f}%")
    print(f"Macro-F1          : {macro_f1:.4f}")
    print(f"Fake (0): Precision={precision_fake:.4f}, Recall={recall_fake:.4f}, F1={f1_fake:.4f}")
    print(f"Real (1): Precision={precision_real:.4f}, Recall={recall_real:.4f}, F1={f1_real:.4f}")
    print("=" * 70)

    # ------------------------- Statistics helpers -------------------------
    def safe_corr(x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]
        if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return {"n": int(len(x)), "pearson_r": None, "spearman_rho": None}
        try:
            pr = float(pearsonr(x, y)[0])
        except Exception:
            pr = None
        try:
            sr = float(spearmanr(x, y)[0])
        except Exception:
            sr = None
        return {"n": int(len(x)), "pearson_r": pr, "spearman_rho": sr}

    def bootstrap_spearman_ci(x, y, n_boot=2000, seed=42):
        """Percentile CI; resamples images within one model, not pooled pairs."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]
        n = len(x)
        if n < 5 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return {"n": int(n), "ci95_low": None, "ci95_high": None}
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            xb, yb = x[idx], y[idx]
            if np.std(xb) < 1e-12 or np.std(yb) < 1e-12:
                continue
            rho = spearmanr(xb, yb)[0]
            if np.isfinite(rho):
                vals.append(float(rho))
        if len(vals) < max(100, n_boot // 10):
            return {"n": int(n), "ci95_low": None, "ci95_high": None}
        low, high = np.percentile(vals, [2.5, 97.5])
        return {"n": int(n), "ci95_low": float(low), "ci95_high": float(high)}

    # ---------------------------- Per-model analysis ----------------------------
    per_model = {}
    per_model_rows = []

    print("\n" + "=" * 118)
    print("PER-MODEL CONTRIBUTION ANALYSIS")
    print("LOO: delta = loss(without model) - full loss; positive means the active model helped.")
    print("LOI: delta = full loss - loss(after adding omitted model); positive means adding it helped.")
    print("=" * 118)
    print(
        f"{'Model':<22} {'N_LOO':>7} {'LOO Help%':>10} {'rho(q,LOO)':>12} "
        f"{'95% CI':>23} {'N_LOI':>7} {'LOI Help%':>10} {'rho(q,LOI)':>12}"
    )
    print("-" * 118)

    for j, model_name in enumerate(model_names):
        active_valid = active_np[:, j] & np.isfinite(loo_np[:, j])
        inactive_valid = (~active_np[:, j]) & np.isfinite(loi_np[:, j])

        q_loo = raw_scores_np[active_valid, j]
        w_loo = weights_np[active_valid, j]
        h_loo = mean_memberships_np[active_valid, j]
        d_loo = loo_np[active_valid, j]

        q_loi = raw_scores_np[inactive_valid, j]
        p_loi = pre_weights_np[inactive_valid, j]
        d_loi = loi_np[inactive_valid, j]

        corr_q_loo = safe_corr(q_loo, d_loo)
        corr_w_loo = safe_corr(w_loo, d_loo)
        corr_h_loo = safe_corr(h_loo, d_loo)
        ci_q_loo = bootstrap_spearman_ci(q_loo, d_loo, seed=42 + j)

        corr_q_loi = safe_corr(q_loi, d_loi)
        corr_p_loi = safe_corr(p_loi, d_loi)
        ci_q_loi = bootstrap_spearman_ci(q_loi, d_loi, seed=142 + j)

        loo_help_pct = float((d_loo > 0).mean() * 100.0) if len(d_loo) else None
        loi_help_pct = float((d_loi > 0).mean() * 100.0) if len(d_loi) else None

        stats = {
            "n_active_loo": int(len(d_loo)),
            "loo_helpful_pct": loo_help_pct,
            "loo_mean_delta": float(np.mean(d_loo)) if len(d_loo) else None,
            "loo_median_delta": float(np.median(d_loo)) if len(d_loo) else None,
            "raw_score_q_vs_loo_delta": corr_q_loo,
            "raw_score_q_vs_loo_delta_spearman_bootstrap_ci95": ci_q_loo,
            "final_weight_vs_loo_delta": corr_w_loo,
            "mean_membership_vs_loo_delta": corr_h_loo,
            "n_inactive_loi": int(len(d_loi)),
            "loi_helpful_pct": loi_help_pct,
            "loi_mean_delta": float(np.mean(d_loi)) if len(d_loi) else None,
            "loi_median_delta": float(np.median(d_loi)) if len(d_loi) else None,
            "raw_score_q_vs_loi_delta": corr_q_loi,
            "raw_score_q_vs_loi_delta_spearman_bootstrap_ci95": ci_q_loi,
            "pre_routing_weight_vs_loi_delta": corr_p_loi,
        }
        per_model[model_name] = stats

        ci_text = (
            f"[{ci_q_loo['ci95_low']:.3f}, {ci_q_loo['ci95_high']:.3f}]"
            if ci_q_loo["ci95_low"] is not None else "NA"
        )
        rho_loo = corr_q_loo["spearman_rho"]
        rho_loi = corr_q_loi["spearman_rho"]
        print(
            f"{model_name:<22} {len(d_loo):>7d} "
            f"{(loo_help_pct if loo_help_pct is not None else float('nan')):>9.2f}% "
            f"{(rho_loo if rho_loo is not None else float('nan')):>12.4f} "
            f"{ci_text:>23} {len(d_loi):>7d} "
            f"{(loi_help_pct if loi_help_pct is not None else float('nan')):>9.2f}% "
            f"{(rho_loi if rho_loi is not None else float('nan')):>12.4f}"
        )

        per_model_rows.append({
            "model_name": model_name,
            **{
                k: (json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v)
                for k, v in stats.items()
            },
        })

    # ---------------------- Per-sample top-1 agreement ----------------------
    top1_matches, top1_chance = [], []
    per_sample_rhos = []
    for s in range(total_samples):
        active_idx = np.where(active_np[s] & np.isfinite(loo_np[s]))[0]
        if len(active_idx) < 2:
            continue
        top_weight_model = active_idx[np.argmax(weights_np[s, active_idx])]
        top_contribution_model = active_idx[np.argmax(loo_np[s, active_idx])]
        top1_matches.append(int(top_weight_model == top_contribution_model))
        top1_chance.append(1.0 / len(active_idx))
        if len(active_idx) >= 3:
            rho = spearmanr(raw_scores_np[s, active_idx], loo_np[s, active_idx])[0]
            if np.isfinite(rho):
                per_sample_rhos.append(float(rho))

    top1_pct = float(np.mean(top1_matches) * 100.0) if top1_matches else None
    chance_pct = float(np.mean(top1_chance) * 100.0) if top1_chance else None
    mean_within_sample_rho = float(np.mean(per_sample_rhos)) if per_sample_rhos else None

    # ------------------------------- Save files -------------------------------
    sample_csv = os.path.join(save_dir, "hfde_relevance_per_sample.csv")
    if sample_rows:
        with open(sample_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(sample_rows[0].keys()))
            writer.writeheader()
            writer.writerows(sample_rows)

    model_csv = os.path.join(save_dir, "hfde_relevance_per_model.csv")
    if per_model_rows:
        with open(model_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_model_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_model_rows)

    analysis = {
        "dataset": getattr(args, "dataset", None),
        "seed": getattr(args, "seed", None),
        "num_test_samples": int(total_samples),
        "num_models": int(num_models),
        "max_logit_reconstruction_error": float(max_reconstruction_error),
        "loo_definition": "BCE(full ensemble without model i, renormalized active weights) - BCE(full ensemble)",
        "loi_definition": "BCE(full ensemble) - BCE(after adding one omitted model using pre-routing softmax weights, renormalized over active+candiate)",
        "per_model": per_model,
        "top1_agreement": {
            "num_samples_with_at_least_two_active_models": int(len(top1_matches)),
            "agreement_pct": top1_pct,
            "sample_specific_chance_baseline_pct": chance_pct,
            "mean_within_sample_spearman_for_samples_with_at_least_three_active": mean_within_sample_rho,
            "num_samples_used_for_within_sample_spearman": int(len(per_sample_rhos)),
        },
        "warning": (
            "Per-model correlations are computed across images separately for each model. "
            "No pooled p-value is reported because model-image pairs are clustered within images. "
            "Bootstrap CIs resample images within each model."
        ),
    }

    json_path = os.path.join(save_dir, "hfde_relevance_analysis.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    summary_path = os.path.join(save_dir, "hfde_relevance_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("HFDE MEMBERSHIP / ROUTING SCORE VALIDATION\n")
        f.write("=" * 88 + "\n")
        f.write(f"Dataset: {getattr(args, 'dataset', None)} | Seed: {getattr(args, 'seed', None)}\n")
        f.write(f"Test samples: {total_samples}\n")
        f.write(f"Maximum logit reconstruction error: {max_reconstruction_error:.10g}\n\n")
        f.write("LOO: positive delta means removing an active model increases BCE loss.\n")
        f.write("LOI: positive delta means adding an omitted model decreases BCE loss.\n")
        f.write("Primary association: Spearman(raw membership score q, contribution delta), per model.\n\n")
        f.write(
            f"{'Model':<22} {'N_LOO':>7} {'Help%':>9} {'Mean LOO Δ':>12} "
            f"{'Spearman q-LOO':>16} {'95% CI':>25} {'N_LOI':>7} {'LOI Help%':>10}\n"
        )
        for name, st in per_model.items():
            ci = st["raw_score_q_vs_loo_delta_spearman_bootstrap_ci95"]
            ci_str = (
                f"[{ci['ci95_low']:.4f}, {ci['ci95_high']:.4f}]"
                if ci["ci95_low"] is not None else "NA"
            )
            rho = st["raw_score_q_vs_loo_delta"].get("spearman_rho")
            f.write(
                f"{name:<22} {st['n_active_loo']:>7d} "
                f"{(st['loo_helpful_pct'] if st['loo_helpful_pct'] is not None else float('nan')):>8.2f}% "
                f"{(st['loo_mean_delta'] if st['loo_mean_delta'] is not None else float('nan')):>12.5f} "
                f"{(rho if rho is not None else float('nan')):>16.5f} {ci_str:>25} "
                f"{st['n_inactive_loi']:>7d} "
                f"{(st['loi_helpful_pct'] if st['loi_helpful_pct'] is not None else float('nan')):>9.2f}%\n"
            )
        f.write("\nTOP-1 agreement (highest final weight vs. largest LOO contribution):\n")
        f.write(f"N = {len(top1_matches)}\n")
        f.write(f"Agreement = {top1_pct if top1_pct is not None else float('nan'):.2f}%\n")
        f.write(f"Sample-specific chance baseline = {chance_pct if chance_pct is not None else float('nan'):.2f}%\n")
        f.write(
            "Mean within-sample Spearman (only samples with >=3 active models) = "
            f"{mean_within_sample_rho if mean_within_sample_rho is not None else float('nan'):.5f}\n"
        )
        f.write("\nInterpretation: these are conditional counterfactual contributions, not calibrated model-competence estimates.\n")

    # Retain original activation statistics output for compatibility.
    activation_mask = (weights_np > activation_threshold)
    activation_stats = {
        "activation_rates_pct": {
            name: float(activation_mask[:, j].mean() * 100.0)
            for j, name in enumerate(model_names)
        },
        "average_weights": {
            name: float(weights_np[:, j].mean()) for j, name in enumerate(model_names)
        },
        "max_weights": {
            name: float(weights_np[:, j].max()) for j, name in enumerate(model_names)
        },
        "active_per_sample_stats": {
            "min": int(activation_mask.sum(axis=1).min()),
            "max": int(activation_mask.sum(axis=1).max()),
            "mean": float(activation_mask.sum(axis=1).mean()),
            "median": float(np.median(activation_mask.sum(axis=1))),
        },
        "per_sample_weights": weights_np.tolist(),
        "per_sample_raw_membership_scores": raw_scores_np.tolist(),
        "per_sample_pre_routing_weights": pre_weights_np.tolist(),
    }
    with open(os.path.join(save_dir, "model_activation_stats.json"), "w", encoding="utf-8") as f:
        json.dump(activation_stats, f, indent=2, ensure_ascii=False)

    # Retain original prediction log and ROC files.
    output_lines = [
        "-" * 100,
        "SUMMARY STATISTICS:",
        "-" * 100,
        f"Overall Accuracy: {acc:.2f}%",
        f"Balanced Accuracy: {balanced_acc:.2f}%",
        f"Macro F1-Score: {macro_f1:.4f}",
        f"Correct Predictions: {correct_count} ({acc:.2f}%)",
        f"Incorrect Predictions: {total_samples - correct_count} ({100.0 - acc:.2f}%)",
        "",
        "SAMPLE-BY-SAMPLE PREDICTIONS:",
        f"{'ID':<10} {'Filename':<60} {'True':<10} {'Pred':<10} {'Correct':<10}",
        "-" * 100,
    ] + prediction_lines
    with open(os.path.join(save_dir, "prediction_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(output_lines))

    roc_json = {
        "metadata": {
            "seed": getattr(args, "seed", None),
            "dataset": getattr(args, "dataset", None),
            "num_samples": int(total_samples),
            "positive_count": int(np.sum(y_true_np)),
            "negative_count": int(total_samples - np.sum(y_true_np)),
            "model": "fuzzy_hesitant_ensemble",
        },
        "y_true": y_true_np.tolist(),
        "y_score": y_score_np.tolist(),
        "y_pred": y_pred_np.tolist(),
    }
    with open(os.path.join(save_dir, "roc_data_test.json"), "w", encoding="utf-8") as f:
        json.dump(roc_json, f, indent=2, ensure_ascii=False)
    with open(os.path.join(save_dir, "roc_data_test.txt"), "w", encoding="utf-8") as f:
        f.write("y_true\ty_score\ty_pred\n")
        for yt, ys, yp in zip(y_true_np, y_score_np, y_pred_np):
            f.write(f"{int(yt)}\t{float(ys):.8f}\t{int(yp)}\n")

    # Keep the original visualization call and return signature.
    vis_dir = os.path.join(save_dir, "visualizations")
    generate_visualizations(
        model, test_loader, device, vis_dir, model_names,
        args.num_grad_cam_samples, args.num_lime_samples,
        args.dataset, is_main=True,
    )

    print(f"\nMaximum logit reconstruction error: {max_reconstruction_error:.10g}")
    print(f"Relevance analysis saved to: {summary_path}")
    print(f"Per-sample CSV saved to: {sample_csv}")
    print(f"Per-model CSV saved to: {model_csv}")
    print(f"Analysis JSON saved to: {json_path}")
    print(f"Top-1 agreement: {top1_pct if top1_pct is not None else float('nan'):.2f}% "
          f"(sample-specific chance: {chance_pct if chance_pct is not None else float('nan'):.2f}%)")

    return acc, y_true_np, y_score_np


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
                        device, save_dir, model_names):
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

    # ✅ دیگر timing برنمی‌گردد
    best_val_acc = train_hesitant_fuzzy(
        ensemble, train_loader, val_loader,
        args.epochs, args.lr, device, args.save_dir, MODEL_NAMES
    )

    ckpt_path = os.path.join(args.save_dir, 'best_hesitant_fuzzy.pt')
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        ensemble.hesitant_fuzzy.load_state_dict(ckpt['hesitant_state_dict'])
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

    # ✅ حذف efficiency_report.json و pipeline_sw.stop()

if __name__ == "__main__":
    main()
