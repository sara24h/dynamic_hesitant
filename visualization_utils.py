import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import os
from tqdm import tqdm
import numpy as np
from typing import List, Tuple
import matplotlib.pyplot as plt
import cv2
import random
from lime import lime_image
from skimage.segmentation import mark_boundaries
from torchvision import transforms
import json

def get_sample_info(dataset, index):
    if hasattr(dataset, 'samples'):
        return dataset.samples[index]
    elif hasattr(dataset, 'dataset'):
        return get_sample_info(dataset.dataset, index)
    else:
        raise AttributeError("Cannot find samples in dataset")

# ================== GRADCAM CLASS ==================
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, score):
        self.model.zero_grad()
        score.backward()
        if self.gradients is None:
            raise RuntimeError("Gradients not captured")
        gradients = self.gradients[0]
        activations = self.activations[0]
        weights = gradients.mean(dim=[1, 2], keepdim=True)
        cam = (weights * activations).sum(dim=0)
        cam = F.relu(cam)
        cam = F.interpolate(cam.unsqueeze(0).unsqueeze(0), size=activations.shape[1:], mode='bilinear', align_corners=False)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.squeeze().cpu().numpy()

# ================== VISUALIZATION FUNCTIONS ==================
def generate_visualizations(ensemble, test_loader, device, vis_dir, model_names,
                           num_gradcam, num_lime, dataset_type, is_main, args=None):
    if not is_main:
        return
    print("="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70)

    dirs = {k: os.path.join(vis_dir, k) for k in ['gradcam', 'lime', 'combined']}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    ensemble.eval()
    local_ensemble = ensemble.module if hasattr(ensemble, 'module') else ensemble
    for model in local_ensemble.models:
        model.eval()

    # ✅ FIX 1: استفاده مستقیم از test_dataset که ترنسفورم‌های صحیح دارد
    test_dataset = test_loader.dataset
    total_samples = len(test_dataset)
    
    # ✅ FIX 2: استخراج دقیق ایندکس خطاها از فایل JSON (به جای random.sample)
    if args and hasattr(args, 'save_dir'):
        roc_path = os.path.join(args.save_dir, 'roc_data_test.json')
        if os.path.exists(roc_path):
            with open(roc_path, 'r') as f:
                roc_data = json.load(f)
            
            y_true = np.array(roc_data['y_true'])
            y_pred = np.array(roc_data['y_pred'])
            
            fp_indices = np.where((y_true == 0) & (y_pred == 1))[0].tolist()  
            fn_indices = np.where((y_true == 1) & (y_pred == 0))[0].tolist() 
            
            print(f"Found {len(fp_indices)} FP and {len(fn_indices)} FN samples from roc_data_test.json")
            
            # ترکیب خطاها برای ویژوالایزیشن
            vis_indices = fp_indices[:num_gradcam] + fn_indices[:num_lime]
        else:
            print(f"WARNING: {roc_path} not found. Falling back to random sampling.")
            vis_count = min(max(num_gradcam, num_lime), total_samples)
            vis_indices = random.sample(range(total_samples), vis_count)
    else:
        print("WARNING: args or save_dir not provided. Falling back to random sampling.")
        vis_count = min(max(num_gradcam, num_lime), total_samples)
        vis_indices = random.sample(range(total_samples), vis_count)

    if len(vis_indices) == 0:
        print("No samples for visualization.")
        return

    for idx, sample_idx in enumerate(vis_indices):
        try:
            # دریافت تصویر نرمالایز شده و لیبل
            image, label_int = test_dataset[sample_idx]
            
            # دریافت مسیر فایل و لیبل واقعی از دیتاست خام
            original_idx = test_dataset.indices[sample_idx]
            path, true_label_int = get_sample_info(test_dataset.dataset, original_idx)
            true_label = int(true_label_int)
        except Exception as e:
            print(f"Error loading sample {sample_idx}: {e}")
            continue

        image = image.unsqueeze(0).to(device)
        
        print(f"\n[Visualization {idx+1}/{len(vis_indices)}]")
        print(f"  Path: {os.path.basename(path)}")
        print(f"  True: {'real' if true_label == 1 else 'fake'}")

        with torch.no_grad():
            output, weights, _, _ = ensemble(image, return_details=True)
        
        # ✅ FIX 3: منطق پیش‌بینی دقیقاً مطابق با final_evaluation_unified
        pred_val = 1 if output.squeeze().item() > 0 else 0
        print(f"  Pred: {'real' if pred_val == 1 else 'fake'}")

        filename = f"sample_{idx}_true{'real' if true_label == 1 else 'fake'}_pred{'real' if pred_val == 1 else 'fake'}.png"

        # دریافت تصویر خام (بدون نرمالایز) برای نمایش بصری و LIME
        try:
            orig_image, _ = test_dataset.dataset[original_idx]
            if not isinstance(orig_image, torch.Tensor):
                orig_image = transforms.ToTensor()(orig_image)
            img_np = orig_image.cpu().permute(1, 2, 0).numpy()
            img_np_uint8 = (img_np * 255).astype(np.uint8)
        except Exception as e:
            print(f"Warning: Could not get original image: {e}")
            img_np_uint8 = None

        # ---------- GradCAM ----------
        if idx < num_gradcam:
            try:
                active_models = torch.where(weights[0] > 1e-4)[0].cpu().tolist()
                combined_cam = None
                
                for i in active_models:
                    model = local_ensemble.models[i]
                    target_layer = model.layer4[2].conv3
                    gradcam = GradCAM(model, target_layer)

                    x_n = local_ensemble.normalizations(image, i)
                    x_n.requires_grad_(True)                      
                    model_out = model(x_n)
                    if isinstance(model_out, (tuple, list)):
                        model_out = model_out[0]
                    
                    score = model_out.squeeze(0) if pred_val == 1 else -model_out.squeeze(0)  
                    cam = gradcam.generate(score)

                    weight = weights[0, i].item()
                    combined_cam = weight * cam if combined_cam is None else combined_cam + weight * cam

                if combined_cam is not None and img_np_uint8 is not None:
                    combined_cam = (combined_cam - combined_cam.min()) / (combined_cam.max() - combined_cam.min() + 1e-8)
                    img_h, img_w = img_np_uint8.shape[:2]
                    combined_cam_resized = cv2.resize(combined_cam, (img_w, img_h))
                    heatmap = cv2.applyColorMap(np.uint8(255 * combined_cam_resized), cv2.COLORMAP_JET)
                    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)  # ✅ تبدیل BGR به RGB
                    heatmap = np.float32(heatmap) / 255
                    overlay = heatmap * 0.4 + (img_np_uint8 / 255.0) * 0.6

                    plt.figure(figsize=(10, 10))
                    plt.imshow(overlay)
                    plt.title(f"GradCAM\nTrue: {'real' if true_label == 1 else 'fake'} | Pred: {'real' if pred_val == 1 else 'fake'}")
                    plt.axis('off')
                    plt.savefig(os.path.join(dirs['gradcam'], filename), bbox_inches='tight', dpi=200)
                    plt.close()
                    print(f"  GradCAM saved")
            except Exception as e:
                print(f"  GradCAM error: {e}")

        # ---------- LIME ----------
        if idx < num_lime and img_np_uint8 is not None:
            try:
                def predict_fn(images):
                    batch = torch.from_numpy(images.transpose(0, 3, 1, 2)).float().to(device) / 255.0
                    with torch.no_grad():
                        outputs, _ = ensemble(batch)
                        probs = torch.sigmoid(outputs).cpu().numpy()
                    return np.hstack([1 - probs, probs])
        
                explainer = lime_image.LimeImageExplainer()
                explanation = explainer.explain_instance(
                    img_np_uint8, predict_fn, top_labels=1, hide_color=0, num_samples=100)
                temp, mask = explanation.get_image_and_mask(
                    explanation.top_labels[0], positive_only=True, num_features=10, hide_rest=True)
                lime_img = mark_boundaries(temp / 255.0, mask)
                lime_img = cv2.resize(lime_img, (256, 256))
        
                plt.figure(figsize=(10, 10))
                plt.imshow(lime_img)
                plt.title(f"LIME\nTrue: {'real' if true_label == 1 else 'fake'} | Pred: {'real' if pred_val == 1 else 'fake'}")
                plt.axis('off')
                plt.savefig(os.path.join(dirs['lime'], filename), bbox_inches='tight', dpi=200)
                plt.close()
                print(f"  LIME saved")
        
                # Combined
                if idx < num_gradcam and 'overlay' in locals():
                    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
                    axes[0].imshow(img_np_uint8 / 255.0)
                    axes[0].set_title("Original")
                    axes[0].axis('off')
                    axes[1].imshow(overlay)
                    axes[1].set_title("GradCAM")
                    axes[1].axis('off')
                    axes[2].imshow(lime_img)
                    axes[2].set_title("LIME")
                    axes[2].axis('off')
                    plt.suptitle(f"True: {'real' if true_label == 1 else 'fake'} | Pred: {'real' if pred_val == 1 else 'fake'}")
                    plt.tight_layout()
                    plt.savefig(os.path.join(dirs['combined'], filename), bbox_inches='tight', dpi=200)
                    plt.close()
                    print(f"  Combined saved")
            except Exception as e:
                print(f"  LIME error: {e}")

    print("="*70)
    print("Visualizations completed!")
    print(f"Saved to: {vis_dir}")
    print("="*70)
