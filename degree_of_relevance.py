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

    Evaluates the ensemble and tests, for every base model separately, the
    association between each membership h_ik and that model's LOO contribution.

    Primary analysis:
        delta_i = BCE(logit_without_active_model_i, y) - BCE(full_ensemble_logit, y)
        Positive delta_i means removing model i increases the loss; hence the
        active model was helpful under the current ensemble configuration.

    For each model i, Spearman correlations are computed between delta_i and:
        - each individual membership h_i1, h_i2, ..., h_iK;
        - the alpha-weighted membership score q_i = sum_k alpha_k * h_ik.

    Bootstrap confidence intervals resample test images within each model.
    Holm correction is applied to the p-values of all individual h_ik tests.
    LOI, pooled correlations, and top-1 agreement are intentionally omitted
    because they are not necessary for the reviewer's specific question.
    """
    import os
    import csv
    import json
    import numpy as np
    import torch
    import torch.nn as nn
    import matplotlib.pyplot as plt
    import seaborn as sns
    from tqdm import tqdm
    from scipy.stats import spearmanr, rankdata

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

    # These are the same shared aggregation coefficients used in the model.
    with torch.no_grad():
        alpha = torch.softmax(
            model.hesitant_fuzzy.aggregation_weights.detach(), dim=0
        )
    num_memberships = int(model.hesitant_fuzzy.num_memberships)
    if alpha.numel() != num_memberships:
        raise RuntimeError(
            f"Expected {num_memberships} aggregation coefficients, got {alpha.numel()}."
        )

    y_true_all, y_score_all, y_pred_all = [], [], []
    weights_all, raw_scores_all, memberships_all = [], [], []
    loo_deltas_all, active_masks_all = [], []
    sample_rows, prediction_lines = [], []

    TP = TN = FP = FN = 0
    max_reconstruction_error = 0.0

    print(
        f"\nRunning unified evaluation + per-membership LOO analysis "
        f"on {num_samples} samples..."
    )

    with torch.no_grad():
        for sample_idx in tqdm(range(num_samples), desc="Final Eval + membership LOO"):
            image, label = test_dataset[sample_idx]
            image = image.unsqueeze(0).to(device)
            label_int = int(label)
            label_t = torch.tensor(
                [float(label_int)], dtype=torch.float32, device=device
            )

            # Retain filenames when the test dataset is a Subset/TransformSubset.
            filename = f"sample_{sample_idx:06d}"
            try:
                if hasattr(test_dataset, "indices") and hasattr(test_dataset, "dataset"):
                    original_idx = test_dataset.indices[sample_idx]
                    source_path, _ = get_sample_info(test_dataset.dataset, original_idx)
                    filename = os.path.basename(str(source_path))
            except Exception:
                pass

            ensemble_logit, final_weights, memberships, individual_outputs = model(
                image, return_details=True
            )

            final_weights_1d = final_weights.reshape(-1).clone()
            memberships_2d = memberships[0]  # (num_models, num_memberships)
            logits_1d = individual_outputs.reshape(-1)

            if final_weights_1d.numel() != num_models:
                raise RuntimeError("Unexpected shape for final routing weights.")
            if memberships_2d.shape != (num_models, num_memberships):
                raise RuntimeError(
                    "Unexpected membership tensor shape: "
                    f"{tuple(memberships_2d.shape)}; expected "
                    f"({num_models}, {num_memberships})."
                )
            if logits_1d.numel() != num_models:
                raise RuntimeError("Unexpected shape for individual model logits.")

            # Membership aggregation used by HFDE: q_i = sum_k alpha_k * h_ik.
            raw_scores = (memberships_2d * alpha.view(1, -1)).sum(dim=1)

            # In HFDE, excluded models have exactly zero final weight. Use > 0
            # rather than an arbitrary 1e-4 threshold so every model that actually
            # contributes to the prediction is included in the LOO analysis.
            active_mask = final_weights_1d > 0.0
            num_active = int(active_mask.sum().item())

            original_logit = ensemble_logit.reshape(-1)[0]
            reconstructed_logit = (final_weights_1d * logits_1d).sum()
            reconstruction_error = float(
                torch.abs(reconstructed_logit - original_logit).item()
            )
            max_reconstruction_error = max(
                max_reconstruction_error, reconstruction_error
            )

            full_loss = float(
                bce_none(ensemble_logit.reshape(1), label_t).item()
            )
            probability = float(torch.sigmoid(original_logit).item())
            prediction = int(probability > 0.5)

            # LOO is defined for active models only and only when at least two
            # models remain available. A one-model sample has no valid LOO
            # counterfactual because removing its only model leaves no ensemble.
            loo_deltas = np.full(num_models, np.nan, dtype=np.float64)
            loo_losses = np.full(num_models, np.nan, dtype=np.float64)
            if num_active >= 2:
                for j in torch.where(active_mask)[0].tolist():
                    loo_weights = final_weights_1d.clone()
                    loo_weights[j] = 0.0
                    remaining_weight = loo_weights.sum()
                    if float(remaining_weight.item()) <= 1e-12:
                        continue
                    loo_weights = loo_weights / remaining_weight
                    loo_logit = (loo_weights * logits_1d).sum().reshape(1)
                    loo_loss = float(bce_none(loo_logit, label_t).item())
                    loo_losses[j] = loo_loss
                    loo_deltas[j] = loo_loss - full_loss

            # Store sample-level arrays for the statistical analysis.
            y_true_all.append(label_int)
            y_score_all.append(probability)
            y_pred_all.append(prediction)
            weights_all.append(final_weights_1d.cpu().numpy())
            raw_scores_all.append(raw_scores.cpu().numpy())
            memberships_all.append(memberships_2d.cpu().numpy())
            loo_deltas_all.append(loo_deltas)
            active_masks_all.append(active_mask.cpu().numpy())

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

            prediction_lines.append(
                f"{sample_idx + 1:<10} {filename[:55]:<60} "
                f"{label_int:<10} {prediction:<10} "
                f"{'Yes' if prediction == label_int else 'No':<10}"
            )

            # One row per sample-model pair. The individual h_ik values are
            # recorded for all models; LOO values exist only for active models.
            for j, model_name in enumerate(model_names):
                row = {
                    "sample_index": sample_idx,
                    "filename": filename,
                    "true_label": label_int,
                    "ensemble_logit": float(original_logit.item()),
                    "ensemble_probability": probability,
                    "ensemble_bce": full_loss,
                    "num_active_models": num_active,
                    "model_name": model_name,
                    "is_active": int(bool(active_mask[j].item())),
                    "raw_membership_score_q": float(raw_scores[j].item()),
                    "final_routing_weight": float(final_weights_1d[j].item()),
                    "individual_logit": (
                        float(logits_1d[j].item()) if bool(active_mask[j].item()) else ""
                    ),
                    "loo_loss_without_model": (
                        float(loo_losses[j]) if np.isfinite(loo_losses[j]) else ""
                    ),
                    "loo_delta_loss_increase": (
                        float(loo_deltas[j]) if np.isfinite(loo_deltas[j]) else ""
                    ),
                }
                for k in range(num_memberships):
                    row[f"membership_h{k + 1}"] = float(memberships_2d[j, k].item())
                sample_rows.append(row)

    # Convert to arrays.
    y_true_np = np.asarray(y_true_all, dtype=np.int64)
    y_score_np = np.asarray(y_score_all, dtype=np.float64)
    y_pred_np = np.asarray(y_pred_all, dtype=np.int64)
    weights_np = np.asarray(weights_all, dtype=np.float64)
    raw_scores_np = np.asarray(raw_scores_all, dtype=np.float64)
    memberships_np = np.asarray(memberships_all, dtype=np.float64)
    loo_np = np.asarray(loo_deltas_all, dtype=np.float64)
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
        yticklabels=["Actual Fake", "Actual Real"],
        cbar=True, annot_kws={"size": 16},
    )
    plt.title(
        f"Confusion Matrix\nAccuracy: {acc:.2f}% | "
        f"Balanced Acc: {balanced_acc:.2f}% | Macro-F1: {macro_f1:.4f}",
        fontsize=13, fontweight="bold",
    )
    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(
        os.path.join(save_dir, "confusion_matrix.png"),
        dpi=300, bbox_inches="tight",
    )
    plt.close()

    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(f"Accuracy          : {acc:.2f}%")
    print(f"Balanced Accuracy : {balanced_acc:.2f}%")
    print(f"Macro-F1          : {macro_f1:.4f}")
    print(
        f"Fake (0): Precision={precision_fake:.4f}, "
        f"Recall={recall_fake:.4f}, F1={f1_fake:.4f}"
    )
    print(
        f"Real (1): Precision={precision_real:.4f}, "
        f"Recall={recall_real:.4f}, F1={f1_real:.4f}"
    )
    print("=" * 70)

    # ------------------------- Correlation/statistics helpers -------------------------
    def spearman_result(x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
            return {"n": int(len(x)), "rho": None, "p_value": None}
        result = spearmanr(x, y)
        rho = float(result.statistic)
        p_value = float(result.pvalue)
        return {"n": int(len(x)), "rho": rho, "p_value": p_value}

    def bootstrap_spearman_ci(x, y, n_boot=3000, seed=42):
        """Percentile CI from image-level resampling within one model."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        n = len(x)
        if n < 5 or np.unique(x).size < 2 or np.unique(y).size < 2:
            return {"n": int(n), "ci95_low": None, "ci95_high": None}

        # Vectorized image-level bootstrap. Spearman correlation is Pearson
        # correlation of average ranks; ranking each bootstrap row preserves
        # correct tie handling while avoiding thousands of Python-level calls.
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, n, size=(n_boot, n))
        xb = x[indices]
        yb = y[indices]
        rank_x = rankdata(xb, axis=1, method="average")
        rank_y = rankdata(yb, axis=1, method="average")
        rank_x -= rank_x.mean(axis=1, keepdims=True)
        rank_y -= rank_y.mean(axis=1, keepdims=True)
        numerator = np.sum(rank_x * rank_y, axis=1)
        denominator = np.sqrt(
            np.sum(rank_x * rank_x, axis=1) * np.sum(rank_y * rank_y, axis=1)
        )
        boot_rhos = np.divide(
            numerator, denominator,
            out=np.full(n_boot, np.nan, dtype=np.float64),
            where=denominator > 0,
        )
        boot_rhos = boot_rhos[np.isfinite(boot_rhos)]
        if len(boot_rhos) < max(100, n_boot // 10):
            return {"n": int(n), "ci95_low": None, "ci95_high": None}
        low, high = np.percentile(boot_rhos, [2.5, 97.5])
        return {
            "n": int(n),
            "ci95_low": float(low),
            "ci95_high": float(high),
        }

    def holm_adjust(p_values):
        """Holm-Bonferroni adjusted p-values; preserves None entries."""
        adjusted = [None] * len(p_values)
        valid_items = [(i, float(p)) for i, p in enumerate(p_values) if p is not None]
        if not valid_items:
            return adjusted
        ordered = sorted(valid_items, key=lambda item: item[1])
        m = len(ordered)
        running_max = 0.0
        for rank, (original_idx, p_value) in enumerate(ordered):
            candidate = min(1.0, (m - rank) * p_value)
            running_max = max(running_max, candidate)
            adjusted[original_idx] = float(running_max)
        return adjusted

    # ------------------ Per-model: q and every individual h_k vs LOO ------------------
    per_model = {}
    per_model_rows = []
    membership_test_refs = []
    membership_p_values = []

    print("\n" + "=" * 116)
    print("MEMBERSHIP-DIMENSION ANALYSIS: each h_ik versus LOO contribution")
    print("LOO delta = BCE(without active model i) - BCE(full ensemble); positive = helpful.")
    print("Correlations are computed separately for each model, on samples where that model is active.")
    print("=" * 116)

    for j, model_name in enumerate(model_names):
        valid = active_np[:, j] & np.isfinite(loo_np[:, j])
        delta = loo_np[valid, j]
        q = raw_scores_np[valid, j]

        helpful_pct = float(np.mean(delta > 0) * 100.0) if len(delta) else None
        mean_delta = float(np.mean(delta)) if len(delta) else None
        median_delta = float(np.median(delta)) if len(delta) else None

        q_corr = spearman_result(q, delta)
        q_ci = bootstrap_spearman_ci(q, delta, seed=4200 + j)
        membership_stats = {}

        print(f"\nModel: {model_name} | N active with valid LOO = {len(delta)}")
        print(
            f"  q_i (alpha-weighted membership): rho="
            f"{q_corr['rho'] if q_corr['rho'] is not None else float('nan'):+.4f}, "
            f"95% CI=[{q_ci['ci95_low'] if q_ci['ci95_low'] is not None else float('nan'):+.4f}, "
            f"{q_ci['ci95_high'] if q_ci['ci95_high'] is not None else float('nan'):+.4f}]"
        )

        for k in range(num_memberships):
            h_values = memberships_np[valid, j, k]
            corr = spearman_result(h_values, delta)
            ci = bootstrap_spearman_ci(
                h_values, delta, seed=10000 + j * 100 + k
            )
            membership_stats[f"h_{k + 1}"] = {
                "spearman": corr,
                "bootstrap_ci95": ci,
            }
            membership_test_refs.append((model_name, k, corr["p_value"]))
            membership_p_values.append(corr["p_value"])

            rho_text = (
                f"{corr['rho']:+.4f}" if corr["rho"] is not None else "NA"
            )
            ci_text = (
                f"[{ci['ci95_low']:+.4f}, {ci['ci95_high']:+.4f}]"
                if ci["ci95_low"] is not None else "NA"
            )
            print(
                f"  h_{k + 1}: rho={rho_text:>8} | 95% CI={ci_text:>23} "
                f"| p={corr['p_value'] if corr['p_value'] is not None else float('nan'):.4g}"
            )

        per_model[model_name] = {
            "n_active_samples_with_valid_loo": int(len(delta)),
            "loo_helpful_percentage": helpful_pct,
            "loo_mean_delta": mean_delta,
            "loo_median_delta": median_delta,
            "q_alpha_weighted_membership_vs_loo": {
                "spearman": q_corr,
                "bootstrap_ci95": q_ci,
            },
            "individual_memberships_vs_loo": membership_stats,
        }

    # Correct the p-values across all model x membership-dimension tests.
    adjusted_p_values = holm_adjust(membership_p_values)
    for (model_name, k, _), adjusted_p in zip(
        membership_test_refs, adjusted_p_values
    ):
        per_model[model_name]["individual_memberships_vs_loo"][f"h_{k + 1}"][
            "spearman"
        ]["p_value_holm"] = adjusted_p

    # One clean row per model and membership dimension for easy manuscript use.
    for model_name, stats in per_model.items():
        for membership_name, result in stats["individual_memberships_vs_loo"].items():
            corr = result["spearman"]
            ci = result["bootstrap_ci95"]
            per_model_rows.append({
                "model_name": model_name,
                "num_active_samples": stats["n_active_samples_with_valid_loo"],
                "loo_helpful_percentage": stats["loo_helpful_percentage"],
                "loo_mean_delta": stats["loo_mean_delta"],
                "loo_median_delta": stats["loo_median_delta"],
                "membership_dimension": membership_name,
                "spearman_rho": corr["rho"],
                "p_value": corr["p_value"],
                "p_value_holm_across_all_h_tests": corr.get("p_value_holm"),
                "bootstrap_ci95_low": ci["ci95_low"],
                "bootstrap_ci95_high": ci["ci95_high"],
            })

    # ------------------------------- Save files -------------------------------
    sample_csv = os.path.join(save_dir, "hfde_membership_loo_per_sample.csv")
    if sample_rows:
        with open(sample_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(sample_rows[0].keys()))
            writer.writeheader()
            writer.writerows(sample_rows)

    model_csv = os.path.join(save_dir, "hfde_membership_loo_per_model.csv")
    if per_model_rows:
        with open(model_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_model_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_model_rows)

    alpha_values = [float(v) for v in alpha.cpu().tolist()]
    analysis = {
        "dataset": getattr(args, "dataset", None),
        "seed": getattr(args, "seed", None),
        "num_test_samples": int(total_samples),
        "num_models": int(num_models),
        "num_membership_dimensions": int(num_memberships),
        "shared_alpha": alpha_values,
        "max_logit_reconstruction_error": float(max_reconstruction_error),
        "loo_definition": (
            "BCE(logit of remaining active models with renormalized original final "
            "weights, y) - BCE(full ensemble logit, y)"
        ),
        "analysis_scope": (
            "For each model separately, correlations are computed across test images "
            "where that model is active and LOO is defined."
        ),
        "primary_tests": "Spearman(h_ik, LOO_delta) for every model i and membership dimension k.",
        "multiple_testing": "Holm-Bonferroni correction across all model x membership-dimension p-values.",
        "bootstrap": "Percentile 95% CI using image-level resampling within each model; 3000 replicates.",
        "per_model": per_model,
        "interpretation_caution": (
            "LOO measures conditional marginal contribution under the current active "
            "ensemble and aggregation weights. A correlation does not establish that "
            "membership values are calibrated competence estimates or causal effects."
        ),
    }

    json_path = os.path.join(save_dir, "hfde_membership_loo_analysis.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    summary_path = os.path.join(save_dir, "hfde_membership_loo_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("HFDE: INDIVIDUAL MEMBERSHIP VALUES vs. LOO CONTRIBUTION\n")
        f.write("=" * 100 + "\n")
        f.write(
            f"Dataset: {getattr(args, 'dataset', None)} | "
            f"Seed: {getattr(args, 'seed', None)}\n"
        )
        f.write(f"Test samples: {total_samples}\n")
        f.write(f"Shared alpha: {alpha_values}\n")
        f.write(f"Maximum logit reconstruction error: {max_reconstruction_error:.10g}\n\n")
        f.write(
            "LOO delta = BCE(without active model) - BCE(full ensemble). "
            "Positive values indicate that the model reduced ensemble loss.\n"
        )
        f.write(
            "Correlations are calculated per model across samples where that model "
            "was active; single-active samples have undefined LOO and are excluded.\n\n"
        )

        for model_name, stats in per_model.items():
            f.write("-" * 100 + "\n")
            f.write(f"Model: {model_name}\n")
            f.write(f"N active samples with valid LOO: {stats['n_active_samples_with_valid_loo']}\n")
            f.write(f"LOO helpful: {stats['loo_helpful_percentage']:.2f}%\n")
            f.write(f"Mean LOO delta: {stats['loo_mean_delta']:.6f}\n")
            f.write(f"Median LOO delta: {stats['loo_median_delta']:.6f}\n")

            q_res = stats["q_alpha_weighted_membership_vs_loo"]
            q_corr = q_res["spearman"]
            q_ci = q_res["bootstrap_ci95"]
            f.write(
                "q_i (alpha-weighted membership): "
                f"Spearman rho={q_corr['rho']}, "
                f"95% CI=[{q_ci['ci95_low']}, {q_ci['ci95_high']}]\n"
            )
            f.write("Individual membership dimensions:\n")
            for membership_name, result in stats["individual_memberships_vs_loo"].items():
                corr = result["spearman"]
                ci = result["bootstrap_ci95"]
                f.write(
                    f"  {membership_name}: rho={corr['rho']}, "
                    f"p={corr['p_value']}, Holm-adjusted p={corr.get('p_value_holm')}, "
                    f"95% CI=[{ci['ci95_low']}, {ci['ci95_high']}]\n"
                )
            f.write("\n")

        f.write("\nInterpretation limitation: LOO is a conditional marginal contribution, "
                "not a calibrated estimate of model competence.\n")

    # Preserve the original activation statistics output.
    activation_mask = active_np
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
        "per_sample_memberships": memberships_np.tolist(),
    }
    with open(
        os.path.join(save_dir, "model_activation_stats.json"),
        "w", encoding="utf-8",
    ) as f:
        json.dump(activation_stats, f, indent=2, ensure_ascii=False)

    # Preserve original prediction log and ROC outputs.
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
    with open(
        os.path.join(save_dir, "prediction_log.txt"),
        "w", encoding="utf-8",
    ) as f:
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
    with open(
        os.path.join(save_dir, "roc_data_test.json"),
        "w", encoding="utf-8",
    ) as f:
        json.dump(roc_json, f, indent=2, ensure_ascii=False)

    with open(
        os.path.join(save_dir, "roc_data_test.txt"),
        "w", encoding="utf-8",
    ) as f:
        f.write("y_true\ty_score\ty_pred\n")
        for yt, ys, yp in zip(y_true_np, y_score_np, y_pred_np):
            f.write(f"{int(yt)}\t{float(ys):.8f}\t{int(yp)}\n")

    # Preserve the original Grad-CAM/LIME visualization call.
    vis_dir = os.path.join(save_dir, "visualizations")
    generate_visualizations(
        model, test_loader, device, vis_dir, model_names,
        args.num_grad_cam_samples, args.num_lime_samples,
        args.dataset, is_main=True,
    )

    print("\n" + "=" * 100)
    print("MEMBERSHIP-LOO ANALYSIS COMPLETED")
    print(f"Maximum logit reconstruction error: {max_reconstruction_error:.10g}")
    print(f"Summary: {summary_path}")
    print(f"Per-sample CSV: {sample_csv}")
    print(f"Per-model/dimension CSV: {model_csv}")
    print(f"Full JSON: {json_path}")
    print("=" * 100)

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
