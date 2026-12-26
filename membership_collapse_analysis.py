import os
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

def _reshape_memberships(memberships, num_models, num_memberships):

    if memberships.dim() == 3:
        return memberships.float()
    B = memberships.shape[0]
    return memberships.view(B, num_models, num_memberships).float()


@torch.no_grad()
def compute_membership_stats(h, low_disp_eps=1e-4, sat_lo=0.01, sat_hi=0.99):

    h = h.float()
    K = h.size(-1)

    # Per-HFE variance (hesitancy) and range
    H = h.var(dim=-1, unbiased=False)                 # (B, N)
    R = h.max(dim=-1).values - h.min(dim=-1).values   # (B, N)

    low_disp_mask = (H < low_disp_eps)                # (B, N)
    sat_mask      = (h < sat_lo) | (h > sat_hi)       # (B, N, K)

    return {
        "num_samples":     int(h.size(0)),
        "num_models":      int(h.size(1)),
        "num_memberships": int(K),

        # --- global hesitancy ---
        "H_avg_mean":      float(H.mean()),
        "H_avg_std":       float(H.std()),

        # --- per-model hesitancy ---
        "H_per_model":     H.mean(dim=0).tolist(),
        "H_per_model_std": H.std(dim=0).tolist(),

        # --- dispersion range ---
        "range_mean":       float(R.mean()),
        "range_per_model":  R.mean(dim=0).tolist(),

        # --- collapse indicators ---
        "low_disp_rate":           float(low_disp_mask.float().mean()),
        "low_disp_rate_per_model": low_disp_mask.float().mean(dim=0).tolist(),
        "sat_rate":                float(sat_mask.float().mean()),
        "sat_rate_per_model":      sat_mask.float().mean(dim=(0, 2)).tolist(),

        # --- global membership distribution ---
        "h_mean": float(h.mean()),
        "h_std":  float(h.std()),
        "h_min":  float(h.min()),
        "h_max":  float(h.max()),

        # --- per membership function k ---
        "h_per_k_mean": h.mean(dim=(0, 1)).tolist(),
        "h_per_k_std":  h.std(dim=(0, 1)).tolist(),
    }


# --------------------------------------------------------------------------- #
# 2. Monitor class                                                           #
# --------------------------------------------------------------------------- #
class MembershipCollapseMonitor:


    def __init__(self,
                 save_dir,
                 dataset_name,
                 num_models=3,
                 num_memberships=3,
                 record_every=1,
                 low_disp_eps=1e-4,
                 sat_lo=0.01,
                 sat_hi=0.99,
                 lite_interval=None):

        os.makedirs(save_dir, exist_ok=True)
        self.save_dir = save_dir
        self.dataset_name = dataset_name
        self.N = num_models
        self.K = num_memberships
        self.record_every = record_every
        self.low_disp_eps = low_disp_eps
        self.sat_lo = sat_lo
        self.sat_hi = sat_hi
        self.lite_interval = lite_interval
        self.records = []   # list of dicts, each with 'epoch' + stats

    # -------- record -------------------------------------------------------- #
    @torch.no_grad()
    def record(self, epoch, model, loader, device):
        # throttle (lite mode for very long trainings)
        if self.lite_interval is not None and epoch > 20:
            if epoch % self.lite_interval != 0:
                return
        elif self.record_every > 1 and epoch % self.record_every != 0:
            return

        model.eval()
        h_all = []
        for images, _ in tqdm(loader,
                              desc=f"[collapse] epoch {epoch}",
                              leave=False):
            images = images.to(device)
            _, _, memberships, _ = model(images, return_details=True)
            h_all.append(memberships.detach().cpu())

        h = torch.cat(h_all, dim=0)
        h = _reshape_memberships(h, self.N, self.K)
        stats = compute_membership_stats(
            h,
            low_disp_eps=self.low_disp_eps,
            sat_lo=self.sat_lo,
            sat_hi=self.sat_hi,
        )
        stats["epoch"] = int(epoch)
        self.records.append(stats)

        print(f"[collapse] {self.dataset_name} epoch {epoch}: "
              f"H_avg={stats['H_avg_mean']:.5f}  "
              f"low_disp={stats['low_disp_rate']:.4f}  "
              f"sat={stats['sat_rate']:.4f}  "
              f"std={stats['h_std']:.4f}")

    # -------- save ---------------------------------------------------------- #
    def save(self):
        path = os.path.join(self.save_dir,
                            f"{self.dataset_name}_membership_collapse.json")
        payload = {
            "dataset": self.dataset_name,
            "num_models": self.N,
            "num_memberships": self.K,
            "low_disp_eps": self.low_disp_eps,
            "sat_range": [self.sat_lo, self.sat_hi],
            "records": self.records,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[collapse] saved -> {path}")
        return path

    # -------- plots --------------------------------------------------------- #
    def plot_evolution(self, figsize=(7, 4.2), dpi=200):
        """
        Two figures:
          <dataset>_H_evolution.png         : H_avg and per-model H_i vs epoch
          <dataset>_collapse_indicators.png : low-dispersion & saturation vs epoch
        """
        if not self.records:
            raise RuntimeError("no records to plot")

        epochs = [r["epoch"] for r in self.records]
        H_avg = [r["H_avg_mean"] for r in self.records]
        H_per_model = np.array([r["H_per_model"] for r in self.records])
        low_disp = [r["low_disp_rate"] for r in self.records]
        sat = [r["sat_rate"] for r in self.records]

        # panel A: hesitancy evolution
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        ax.plot(epochs, H_avg, "-o", lw=1.8, ms=4,
                label=r"$H_{\mathrm{avg}}$", color="black")
        for i in range(H_per_model.shape[1]):
            ax.plot(epochs, H_per_model[:, i], "--s", lw=1.1, ms=3,
                    label=rf"$H_{{{i+1}}}$")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean hesitancy (variance of memberships)")
        ax.set_title(f"Membership diversity vs. epoch ({self.dataset_name})")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=2, frameon=True)
        fig.tight_layout()
        out1 = os.path.join(self.save_dir,
                            f"{self.dataset_name}_H_evolution.png")
        fig.savefig(out1)
        plt.close(fig)

        # panel B: collapse indicators
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        ax.plot(epochs, low_disp, "-o", lw=1.6, ms=4,
                label=r"low-dispersion rate ($H_i<\epsilon$)")
        ax.plot(epochs, sat, "-^", lw=1.6, ms=4,
                label=r"saturation rate ($h_{ik}<0.01$ or $>0.99$)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1)
        ax.set_title(f"Collapse indicators vs. epoch ({self.dataset_name})")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        out2 = os.path.join(self.save_dir,
                            f"{self.dataset_name}_collapse_indicators.png")
        fig.savefig(out2)
        plt.close(fig)

        return out1, out2

    @torch.no_grad()
    def plot_violin(self, model, loader, device, figsize=(7, 4.2), dpi=200):
        """
        Two figures:
          <dataset>_h_violin.png : violin plots per model
          <dataset>_h_hist.png   : histograms per model
        Uses the CURRENT state of `model`, so call at the end of training.
        """
        try:
            import pandas as pd  # optional, only needed here
        except ImportError:
            pd = None

        model.eval()
        h_all = []
        for images, _ in tqdm(loader, desc="[collapse] violin", leave=False):
            images = images.to(device)
            _, _, memberships, _ = model(images, return_details=True)
            h_all.append(memberships.detach().cpu())

        h = torch.cat(h_all, dim=0)
        h = _reshape_memberships(h, self.N, self.K).numpy()   # (B, N, K)

        # ---- violin ----
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        if pd is not None:
            rows = []
            for i in range(self.N):
                for v in h[:, i, :].reshape(-1):
                    rows.append({"Model": f"Model {i+1}", "h": float(v)})
            df = pd.DataFrame(rows)
            try:
                sns.violinplot(data=df, x="Model", y="h",
                               inner="quartile", cut=0,
                               density_norm="width", ax=ax)
            except TypeError:
                # older seaborn
                sns.violinplot(data=df, x="Model", y="h",
                               inner="quartile", cut=0,
                               scale="width", ax=ax)
        else:
            data = [h[:, i, :].reshape(-1) for i in range(self.N)]
            ax.violinplot(data, showmedians=True)
        ax.set_ylim(0, 1)
        ax.set_ylabel(r"Membership degree $h_{ik}$")
        ax.set_title(f"Membership distribution at final epoch "
                     f"({self.dataset_name})")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        out1 = os.path.join(self.save_dir,
                            f"{self.dataset_name}_h_violin.png")
        fig.savefig(out1)
        plt.close(fig)

        # ---- histogram per model ----
        fig, axes = plt.subplots(1, self.N,
                                 figsize=(3.2 * self.N, 3.0),
                                 dpi=dpi, sharey=True)
        if self.N == 1:
            axes = [axes]
        for i, ax in enumerate(axes):
            ax.hist(h[:, i, :].reshape(-1), bins=40,
                    color="steelblue", alpha=0.85, edgecolor="white")
            ax.set_title(f"Model {i+1}")
            ax.set_xlabel(r"$h_{ik}$")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Count")
        fig.suptitle(f"Histogram of memberships ({self.dataset_name})")
        fig.tight_layout()
        out2 = os.path.join(self.save_dir,
                            f"{self.dataset_name}_h_hist.png")
        fig.savefig(out2)
        plt.close(fig)

        return out1, out2

    # -------- LaTeX export -------------------------------------------------- #
    def export_latex(self, out_tex=None):

        if not self.records:
            raise RuntimeError("no records to export")

        last = self.records[-1]
        H1, H2, H3 = last["H_per_model"]

        lines = []
        lines.append(r"\begin{table}[t]")
        lines.append(r"\centering")
        lines.append(
            r"\caption{Membership diversity statistics on the validation split "
            r"of " + self.dataset_name + r" at the final recorded epoch. "
            r"$H_{\mathrm{avg}}$ is the mean hesitancy across models; "
            r"$H_1/H_2/H_3$ are per-model hesitancies; "
            r"Mean $R$ is the mean range of the $K$ membership degrees; "
            r"low-dispersion rate is the fraction of HFEs with "
            r"$H_i<10^{-4}$; saturation rate is the fraction of memberships "
            r"with $h_{ik}<0.01$ or $h_{ik}>0.99$; "
            r"$\mathrm{std}(h_{ik})$ is the standard deviation of all "
            r"membership degrees.}"
        )
        lines.append(r"\label{tab:membership_collapse}")
        lines.append(r"\small")
        lines.append(r"\begin{tabular}{@{}lcccccc@{}}")
        lines.append(r"\toprule")
        lines.append(
            r"Dataset & $H_{\mathrm{avg}}$ & $H_1/H_2/H_3$ & Mean $R$ & "
            r"Low-disp.\ rate & Sat.\ rate & $\mathrm{std}(h_{ik})$ \\"
        )
        lines.append(r"\midrule")
        lines.append(
            f"{self.dataset_name} & {last['H_avg_mean']:.5f} & "
            f"{H1:.4f}/{H2:.4f}/{H3:.4f} & "
            f"{last['range_mean']:.4f} & "
            f"{last['low_disp_rate']:.4f} & "
            f"{last['sat_rate']:.4f} & "
            f"{last['h_std']:.4f} \\\\"
        )
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}")
        lines.append("")

        lines.append(r"\begin{table}[t]")
        lines.append(r"\centering")
        lines.append(
            r"\caption{Evolution of membership diversity during training on "
            + self.dataset_name + r" (validation split).}"
        )
        lines.append(r"\label{tab:membership_epoch}")
        lines.append(r"\small")
        lines.append(r"\begin{tabular}{@{}ccccc@{}}")
        lines.append(r"\toprule")
        lines.append(
            r"Epoch & $H_{\mathrm{avg}}$ & Mean $R$ & "
            r"Low-disp.\ rate & Sat.\ rate \\"
        )
        lines.append(r"\midrule")
        for r in self.records:
            lines.append(
                f"{r['epoch']} & {r['H_avg_mean']:.5f} & "
                f"{r['range_mean']:.4f} & "
                f"{r['low_disp_rate']:.4f} & "
                f"{r['sat_rate']:.4f} \\\\"
            )
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}")

        tex = "\n".join(lines)
        if out_tex is not None:
            with open(out_tex, "w", encoding="utf-8") as f:
                f.write(tex)
            print(f"[collapse] LaTeX -> {out_tex}")
        return tex


# --------------------------------------------------------------------------- #
# 3. Optional post-hoc check on a single checkpoint (if you do not want to re-train) #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_final_checkpoint_check(model, loader, device,
                               dataset_name, save_dir,
                               num_models=3, num_memberships=3):

    model.eval()
    h_all = []
    for images, _ in tqdm(loader, desc="[collapse] post-hoc"):
        images = images.to(device)
        _, _, memberships, _ = model(images, return_details=True)
        h_all.append(memberships.detach().cpu())
    h = torch.cat(h_all, dim=0)
    h = _reshape_memberships(h, num_models, num_memberships)
    stats = compute_membership_stats(h)

    os.makedirs(save_dir, exist_ok=True)
    out = os.path.join(save_dir,
                       f"{dataset_name}_final_membership_stats.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[collapse] final stats -> {out}")
    return stats
