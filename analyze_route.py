import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

# <<< نام فایل آموزش خودت (بدون .py) >>>
from TRAIN_SCRIPT import FuzzyHesitantEnsemble, load_pruned_models, set_seed
from old_dataset_utils import create_dataloaders


@torch.no_grad()
def collect(model, loader, device):
    W, M, L, Y, Z = [], [], [], [], []
    for x, y in loader:
        x = x.to(device)
        z, w, memb, _ = model(x, return_details=True)
        # همه‌ی مدل‌ها روی همه‌ی نمونه‌ها (forward مدل‌های غیرفعال را صفر می‌گذارد)
        logits = []
        for i, m in enumerate(model.models):
            out = m(model.normalizations(x, i))
            if isinstance(out, (tuple, list)):
                out = out[0]
            logits.append(out.view(-1))
        W.append(w.cpu()); M.append(memb.cpu()); Z.append(z.view(-1).cpu())
        L.append(torch.stack(logits, 1).cpu()); Y.append(y.view(-1).cpu())
    return [torch.cat(t).numpy() for t in (W, M, L, Y, Z)]


def bce(z, y):
    return np.logaddexp(0, z) - y * z


def analyze(model, loader, device, tag):
    W, M, L, y, Z = collect(model, loader, device)
    Y = y.reshape(-1, 1)
    print(f"\n{'=' * 20} {tag} (n={len(y)}, positive rate={y.mean():.4f}) {'=' * 20}")
    print("HFDE acc / BCE    :", ((Z > 0) == y).mean(), bce(Z, y).mean())
    print("model acc         :", ((L > 0) == Y).mean(0))
    print("model BCE         :", bce(L, Y).mean(0))
    print("predicted positive:", (L > 0).mean(0))
    print("activation rate   :", (W > 0).mean(0))
    print("top-1 rate        :", np.bincount(W.argmax(1), minlength=3) / len(y))
    print("mean weight       :", W.mean(0))
    print("weight std        :", W.std(0))
    print("mean membership (model x function):\n", M.mean(0))
    hes = M.var(axis=2).mean(axis=1)
    print("hesitancy fallback rate:", (hes > model.hesitancy_threshold).mean())
    for c in (0, 1):
        s = y == c
        print(f"class {c}: weight={W[s].mean(0)}  BCE={bce(L[s], Y[s]).mean(0)}")

    def report(name, w):
        z = (w * L).sum(1) / w.sum(1)
        print(f"  {name:8s} acc={((z > 0) == y).mean():.4f}  BCE={bce(z, y).mean():.4f}")

    report("equal", np.ones_like(L))
    for i in range(3):
        report(f"only M{i + 1}", np.tile(np.eye(3)[i], (len(y), 1)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ensemble_ckpt", required=True)
    p.add_argument("--model_paths", nargs=3, required=True, help="به ترتیب 140k 200k 190k")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--batch_size", type=int, required=True)
    p.add_argument("--cum_weight_threshold", type=float, required=True)
    p.add_argument("--hesitancy_threshold", type=float, required=True)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ensemble_ckpt, map_location="cpu", weights_only=False)
    set_seed(ck["seed"])

    # checkpointهای پایه فقط برای masks معماری pruned لازم‌اند
    models = load_pruned_models(a.model_paths, device)
    assert len(models) == 3
    ens = FuzzyHesitantEnsemble(
        models, ck["means"], ck["stds"],
        cum_weight_threshold=a.cum_weight_threshold,
        hesitancy_threshold=a.hesitancy_threshold).to(device)
    ens.load_state_dict(ck["ensemble_state_dict"])
    ens.eval()

    train_loader, _, test_loader = create_dataloaders(
        a.data_dir, a.batch_size, dataset_type="wild",
        is_distributed=False, seed=ck["seed"], is_main=True)

    # train بدون augmentation
    train_ds, test_ds = train_loader.dataset, test_loader.dataset
    assert hasattr(train_ds, "transform") and hasattr(test_ds, "transform"), \
        "کلاس TransformSubset را بررسی کن"
    train_ds.transform = test_ds.transform
    train_eval = DataLoader(train_ds, batch_size=a.batch_size, shuffle=False, num_workers=2)

    analyze(ens, test_loader, device, "Wild TEST")
    analyze(ens, train_eval, device, "Wild TRAIN")


if __name__ == "__main__":
    main()
