import os
import random
from collections import Counter

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms, datasets


FORCED_TEST_IMAGES = {
    'hard_fake_real': ['real_167.jpg', 'real_79.jpg', 'real_558.jpg', 'real_40.jpg', 'real_579.jpg','fake_271.jpg','fake_505.jpg','fake_550.jpg','fake_386.jpg','fake_393.jpg'],
    # 'uadfV': ['0012_fake/000.png'],
}

IMG_EXT = ('.png', '.jpg', '.jpeg')


def list_images(folder):
    return [f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT)]


# ================== DATASET CLASSES ==================
class ImageListDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


class CustomGenAIDataset(ImageListDataset):
    def __init__(self, root_dir, fake_classes, real_class, transform=None):
        super().__init__(root_dir, transform)
        for class_name, label in [(c, 0) for c in fake_classes] + [(real_class, 1)]:
            path = os.path.join(root_dir, class_name)
            if not os.path.exists(path):
                print(f"[Warning] Path not found: {path}")
                continue
            self.samples += [(os.path.join(path, f), label) for f in list_images(path)]
        print(f"[CustomGenAIDataset] Total images: {len(self.samples)}")


class NewGenAIDataset(ImageListDataset):
    def __init__(self, root_dir, transform=None):
        super().__init__(root_dir, transform)
        label_map = {'fake': 0, 'real': 1}
        for dirpath, _, filenames in os.walk(root_dir):
            name = os.path.basename(dirpath)
            if name in label_map:
                self.samples += [(os.path.join(dirpath, f), label_map[name])
                                 for f in filenames if f.lower().endswith(IMG_EXT)]
        print(f"[NewGenAIDataset] Total images: {len(self.samples)}")


class UADFVDataset(ImageListDataset):
    def __init__(self, root_dir, transform=None):
        super().__init__(root_dir, transform)
        self.class_to_idx = {'fake': 0, 'real': 1}
        self.classes = list(self.class_to_idx)
        for class_name, label in self.class_to_idx.items():
            frames_dir = os.path.join(root_dir, class_name, 'frames')
            if not os.path.exists(frames_dir):
                continue
            for subdir in os.listdir(frames_dir):
                subdir_path = os.path.join(frames_dir, subdir)
                if os.path.isdir(subdir_path):
                    self.samples += [(os.path.join(subdir_path, f), label)
                                     for f in list_images(subdir_path)]


class ArtiFaceDataset(ImageListDataset):
    def __init__(self, root_dir, transform=None):
        super().__init__(root_dir, transform)
        for top, label in [('Fake', 0), ('Real', 1)]:
            top_path = os.path.join(root_dir, top)
            if not os.path.exists(top_path):
                print(f"[Warning] Path not found: {top_path}")
                continue
            for subdir in sorted(os.listdir(top_path)):
                path = os.path.join(top_path, subdir)
                if os.path.isdir(path):
                    self.samples += [(os.path.join(path, f), label) for f in list_images(path)]
        print(f"[ArtiFaceDataset] Total images: {len(self.samples)}")


class TransformSubset(Subset):
    """Subset with its own transform."""
    def __init__(self, dataset, indices, transform):
        super().__init__(dataset, indices)
        self.transform = transform
        self.forced_indices = []

    def __getitem__(self, idx):
        original_idx = self.indices[idx]
        if hasattr(self.dataset, 'samples'):
            img_path, label = self.dataset.samples[original_idx]
            img = Image.open(img_path).convert('RGB')
        else:
            img, label = self.dataset[original_idx]
        if self.transform:
            img = self.transform(img)
        return img, label

    def __getitems__(self, indices):
        return [self.__getitem__(i) for i in indices]


# ================== UTILITY FUNCTIONS ==================
def get_sample_info(dataset, index):
    if hasattr(dataset, 'samples'):
        return dataset.samples[index]
    if hasattr(dataset, 'dataset'):
        return get_sample_info(dataset.dataset, index)
    raise AttributeError("Cannot find samples in dataset")


# ================== FORCED TEST IMAGES ==================
def resolve_forced(dataset, entries):
    """Turn indices / path endings into dataset indices. Each must match exactly once."""
    paths = [p.replace('\\', '/') for p, _ in dataset.samples]
    result = []
    for entry in entries:
        if isinstance(entry, int):
            if not 0 <= entry < len(paths):
                raise ValueError(f"Index out of range: {entry}")
            matches = [entry]
        else:
            key = '/' + entry.replace('\\', '/').lstrip('/')
            matches = [i for i, p in enumerate(paths) if ('/' + p.lstrip('/')).endswith(key)]
        if len(matches) != 1:
            raise ValueError(f"'{entry}' matched {len(matches)} images; give a longer path.")
        if matches[0] not in result:
            result.append(matches[0])
    return result


def force_into_test(dataset, train, val, test, forced, seed=42):
    """Swap each forced image with a same-class test image (sizes and ratios unchanged)."""
    train, val, test = list(train), list(val), list(test)
    rng = random.Random(seed)
    for w in forced:
        if w in test:
            continue
        source = train if w in train else val
        label = dataset.samples[w][1]
        candidates = [i for i in test if i not in forced and dataset.samples[i][1] == label]
        if not candidates:
            raise ValueError("Too many forced images for one class.")
        partner = rng.choice(candidates)
        source[source.index(w)] = partner
        test[test.index(partner)] = w
    return train, val, test


# ================== SPLITS ==================
def create_standard_reproducible_split(dataset, train_ratio=0.7, val_ratio=0.15,
                                       test_ratio=0.15, seed=42):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    indices = list(range(len(dataset)))
    labels = [dataset.samples[i][1] for i in indices]
    train_val, test = train_test_split(
        indices, test_size=test_ratio, random_state=42, stratify=labels)
    train, val = train_test_split(
        train_val, test_size=val_ratio / (train_ratio + val_ratio), random_state=42,
        stratify=[labels[i] for i in train_val])
    return train, val, test


def video_id_of(img_path):
    return os.path.basename(os.path.dirname(img_path)).replace('_fake', '')


def create_video_level_uadfV_split(dataset, train_ratio=0.7, val_ratio=0.15,
                                   test_ratio=0.15, seed=42, forced=()):
    """Video-level split. A forced frame moves its WHOLE video pair to test."""
    all_ids = sorted({video_id_of(p) for p, _ in dataset.samples})
    print(f"[Split] Found {len(all_ids)} unique video pairs (Real+Fake).")
    train_val, test_ids = train_test_split(all_ids, test_size=test_ratio, random_state=42)
    train_ids, val_ids = train_test_split(
        train_val, test_size=val_ratio / (train_ratio + val_ratio), random_state=42)

    forced_ids = sorted({video_id_of(dataset.samples[i][0]) for i in forced})
    rng = random.Random(42)
    for vid in forced_ids:
        if vid in test_ids:
            continue
        source = train_ids if vid in train_ids else val_ids
        candidates = [v for v in test_ids if v not in forced_ids]
        if not candidates:
            raise ValueError("Too many forced videos.")
        partner = rng.choice(candidates)
        source[source.index(vid)] = partner
        test_ids[test_ids.index(partner)] = vid

    train, val, test = [], [], []
    for idx, (path, _) in enumerate(dataset.samples):
        vid = video_id_of(path)
        if vid in test_ids:
            test.append(idx)
        elif vid in val_ids:
            val.append(idx)
        else:
            train.append(idx)
    return train, val, test


def prepare_dataset(base_dir: str, dataset_type: str, seed: int = 42):
    folder_datasets = {
        'real_fake': ['training_fake', 'training_real'],
        'hard_fake_real': ['fake', 'real'],
        'deepflux': ['Fake', 'Real'],
        'real_fake_dataset': ['face_fake', 'face_real'],
        'deepfake_lab': ['training_fake', 'training_real'],
        '20k': ['Deepfake', 'Real'],
    }
    print(f"\n[Dataset Loading] Processing: {dataset_type}")
    to_tensor = transforms.Compose([transforms.ToTensor()])

    if dataset_type == 'custom_genai':
        full = CustomGenAIDataset(base_dir, ['DALL-E', 'DeepFaceLab', 'Midjourney', 'StyleGAN'],
                                  'Real', transform=to_tensor)
    elif dataset_type == 'custom_genai_v2':
        full = NewGenAIDataset(base_dir, transform=to_tensor)
    elif dataset_type == 'artiface':
        full = ArtiFaceDataset(base_dir, transform=to_tensor)
    elif dataset_type == 'uadfV':
        if not os.path.exists(base_dir):
            raise FileNotFoundError(f"UADFV dataset directory not found: {base_dir}")
        full = UADFVDataset(base_dir, transform=to_tensor)
    elif dataset_type in folder_datasets:
        folders = folder_datasets[dataset_type]
        has_all = lambda d: all(os.path.exists(os.path.join(d, f)) for f in folders)
        data_dir = base_dir if has_all(base_dir) else os.path.join(base_dir, dataset_type)
        if not has_all(data_dir):
            raise FileNotFoundError(f"Could not find folders {folders} in {base_dir}")
        full = datasets.ImageFolder(data_dir, transform=to_tensor)
    else:
        raise ValueError(f"Unknown dataset_type: {dataset_type}")

    forced = resolve_forced(full, FORCED_TEST_IMAGES.get(dataset_type, []))

    if dataset_type == 'uadfV':
        train, val, test = create_video_level_uadfV_split(full, forced=forced)
        for name, idxs in [("Train", train), ("Validation", val), ("Test", test)]:
            c = Counter(full.samples[i][1] for i in idxs)
            print(f"\n{name}\n Fake: {c[0]}\n Real: {c[1]}")
    else:
        train, val, test = create_standard_reproducible_split(full)
        train, val, test = force_into_test(full, train, val, test, forced)

    if forced:
        assert set(forced) <= set(test)
        assert not set(forced) & set(train + val)
        print("\n[Forced test images]")
        for i in forced:
            print(f"  index {i}: {full.samples[i][0]}")

    return full, train, val, test, forced


def worker_init_fn(worker_id):
    import torch
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloaders(base_dir: str, batch_size: int, num_workers: int = 4,
                       dataset_type: str = 'wild', is_distributed: bool = False,
                       seed: int = 42, is_main: bool = True):
    train_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(256),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.2, 0.2),
        transforms.ToTensor(),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
    ])

    if dataset_type == 'wild':
        if FORCED_TEST_IMAGES.get('wild'):
            raise ValueError("'wild' has predefined folders; forced images are not supported.")
        sets = []
        for split in ['train', 'valid', 'test']:
            path = os.path.join(base_dir, split)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Folder not found: {path}")
            sets.append(datasets.ImageFolder(path, transform=train_tf if split == 'train' else eval_tf))
        train_set, val_set, test_set = sets
    else:
        full, train, val, test, forced = prepare_dataset(base_dir, dataset_type, seed=42)
        train_set = TransformSubset(full, train, train_tf)
        val_set = TransformSubset(full, val, eval_tf)
        test_set = TransformSubset(full, test, eval_tf)
        test_set.forced_indices = forced

    def loader(ds, is_train):
        sampler = DistributedSampler(ds, shuffle=is_train) if is_distributed else None
        return DataLoader(ds, batch_size=batch_size, shuffle=is_train and sampler is None,
                          sampler=sampler, num_workers=num_workers, pin_memory=True,
                          drop_last=is_train, worker_init_fn=worker_init_fn)

    loaders = loader(train_set, True), loader(val_set, False), loader(test_set, False)
    if is_main:
        print(f"DataLoaders ready ({dataset_type}) | "
              f"Train: {len(train_set):,}, Val: {len(val_set):,}, Test: {len(test_set):,}")
    return loaders
