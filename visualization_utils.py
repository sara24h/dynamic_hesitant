"""Grad-CAM and LIME visualizations for TEST samples of the HFDE ensemble."""
import json
import os
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from lime import lime_image
from skimage.segmentation import mark_boundaries

CLASS_NAMES = ['fake', 'real']   # fake = 0, real = 1


def gradcam_map(model, layer, x, sign):
    """Grad-CAM of one base model. sign=+1 explains 'real', sign=-1 explains 'fake'."""
    store = {}
    handle = layer.register_forward_hook(lambda m, i, o: store.update(a=o))
    try:
        with torch.enable_grad():
            out = model(x.detach().requires_grad_(True))
            if isinstance(out, (tuple, list)):
                out = out[0]
            grad = torch.autograd.grad(sign * out.sum(), store['a'])[0]
    finally:
        handle.remove()   # no hooks left on the model
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store['a']).sum(dim=1))[0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy()


def ensemble_gradcam(net, x, weights, sign, size):
    """Weighted sum of the Grad-CAM maps of the ACTIVE models, resized to (H, W)."""
    total = 0
    for m in torch.where(weights > 0)[0].tolist():
        model = net.models[m]
        cam = gradcam_map(model, model.layer4[-1], net.normalizations(x, m), sign)
        total = total + weights[m].item() * cam
    total = (total - total.min()) / (total.max() - total.min() + 1e-8)
    return cv2.resize(total, (size[1], size[0]))


def overlay_heatmap(img, cam, alpha=0.4):
    """img: RGB float in [0,1]. Red = high, blue = low."""
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB) / 255.0
    return np.clip(alpha * heat + (1 - alpha) * img, 0, 1)


def lime_explanation(net, img_u8, device, seed, num_samples=100):
    def predict_fn(images):
        batch = torch.from_numpy(images.transpose(0, 3, 1, 2)).float().to(device) / 255.0
        with torch.no_grad():
            out, _ = net(batch)
            prob = torch.sigmoid(out).cpu().numpy()
        return np.hstack([1 - prob, prob])

    explainer = lime_image.LimeImageExplainer(random_state=seed)
    exp = explainer.explain_instance(
        img_u8, predict_fn, top_labels=1, hide_color=0,
        num_samples=num_samples, random_seed=seed)
    temp, mask = exp.get_image_and_mask(
        exp.top_labels[0], positive_only=True, num_features=10, hide_rest=True)
    return mark_boundaries(temp / 255.0, mask)


def select_test_samples(save_dir, num_samples_in_test, n_per_group, seed):
    """Random TN / TP / FP / FN samples, taken from the saved test predictions."""
    with open(os.path.join(save_dir, 'roc_data_test.json'), encoding='utf-8') as f:
        roc = json.load(f)
    pairs = list(zip(roc['y_true'], roc['y_pred']))
    if len(pairs) != num_samples_in_test:
        raise ValueError("Prediction file and test set differ in size "
                         "(were samples skipped during evaluation?)")

    rng = random.Random(seed)
    selected = []
    
    # اگر n_per_group >= تعداد کل، همه را انتخاب کن
    for group, t, p in [('TN', 0, 0), ('TP', 1, 1), ('FP', 0, 1), ('FN', 1, 0)]:
        ids = [i for i, pair in enumerate(pairs) if pair == (t, p)]
        print(f"  {group}: {len(ids)} test samples")
        
        # اگر n_per_group خیلی بزرگ باشد، همه را انتخاب کن
        num_to_select = min(n_per_group, len(ids))
        selected += [(group, i) for i in rng.sample(ids, num_to_select)]
    
    return selected


def generate_visualizations(ensemble, test_loader, device, vis_dir, model_names,
                            num_gradcam, num_lime, dataset_type, is_main, args=None):
    if not is_main:
        return
    if args is None:
        raise ValueError("Pass args=args (args.save_dir and args.seed are needed).")
    n_per_group = max(num_gradcam, num_lime)
    if n_per_group <= 0:
        return

    print("=" * 70)
    print("GENERATING VISUALIZATIONS (test set only)")
    print("=" * 70)
    os.makedirs(vis_dir, exist_ok=True)

    ensemble.eval()
    net = ensemble.module if hasattr(ensemble, 'module') else ensemble
    test_ds = test_loader.dataset
    
    # ═══════════════════════════════════════════════════════════════
    # انتخاب نمونه‌ها: ترکیب forced_indices + نمونه‌های تصادفی
    # ═══════════════════════════════════════════════════════════════
    forced = getattr(test_ds, 'forced_indices', [])
    
    if forced:
        # ابتدا ایندکس‌های اجباری را پیدا کن
        forced_local_indices = []
        for global_idx in forced:
            if hasattr(test_ds, 'indices'):
                if global_idx in test_ds.indices:
                    local_idx = test_ds.indices.index(global_idx)
                    forced_local_indices.append(local_idx)
            else:
                forced_local_indices.append(global_idx)
        
        print(f"  Forced samples: {len(forced_local_indices)}")
        
        # سپس نمونه‌های تصادفی را انتخاب کن
        random_selected = select_test_samples(
            args.save_dir, len(test_ds), n_per_group, args.seed
        )
        
        # حذف تکراری‌ها
        forced_set = set(forced_local_indices)
        random_selected = [(g, i) for g, i in random_selected if i not in forced_set]
        
        # ترکیب: ابتدا forced، سپس random
        selected = [('forced', i) for i in forced_local_indices] + random_selected
        
        print(f"  Total selected: {len(selected)} "
              f"(forced: {len(forced_local_indices)}, random: {len(random_selected)})")
    else:
        # حالت عادی: فقط نمونه‌های تصادفی
        selected = select_test_samples(
            args.save_dir, len(test_ds), n_per_group, args.seed
        )
        print(f"  Total selected: {len(selected)} (all random)")

    # ═══════════════════════════════════════════════════════════════
    # تولید ویژوالایزیشن
    # ═══════════════════════════════════════════════════════════════
    log = []
    for group, i in selected:
        image, label = test_ds[i]
        if hasattr(test_ds, 'indices'):
            path = test_ds.dataset.samples[test_ds.indices[i]][0]
        else:
            path = test_ds.samples[i][0]

        x = image.unsqueeze(0).to(device)
        img = image.permute(1, 2, 0).numpy()
        img_u8 = np.round(img * 255).astype(np.uint8)

        with torch.no_grad():
            output, weights, _, _ = net(x, return_details=True)
        pred = int(output.item() > 0)
        prob_real = torch.sigmoid(output).item()
        w = weights[0]

        cam = ensemble_gradcam(net, x, w, 1.0 if pred == 1 else -1.0, img.shape[:2])
        overlay = overlay_heatmap(img, cam)
        lime_img = lime_explanation(net, img_u8, device, args.seed)

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        for ax, pic, title in zip(axes, [img, overlay, lime_img],
                                  ['Original', 'Grad-CAM', 'LIME']):
            ax.imshow(pic)
            ax.set_title(title)
            ax.axis('off')
        fig.suptitle(f"True: {CLASS_NAMES[int(label)]} | Pred: {CLASS_NAMES[pred]}")
        fig.tight_layout()

        stem = f"{group}_{i}_{os.path.splitext(os.path.basename(path))[0]}"
        fig.savefig(os.path.join(vis_dir, stem + '.png'), dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"  saved {stem}.png")

        weight_text = ", ".join(f"{name}={v:.3f}" for name, v in zip(model_names, w.tolist()))
        log.append(f"{stem}\t{path}\t{prob_real:.6f}\t{weight_text}")

    with open(os.path.join(vis_dir, 'selected_samples.txt'), 'w', encoding='utf-8') as f:
        f.write("file\tsource_path\tprob_real\tmodel_weights\n" + "\n".join(log))
    print(f"Saved to: {vis_dir}")
