import os
import json
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torchvision.io import decode_image, ImageReadMode
from torchvision.transforms import v2 #https://docs.pytorch.org/vision/main/auto_examples/transforms/plot_transforms_getting_started.html
from torchvision import tv_tensors # debug with claude

DATA_ROOT = os.environ.get("S5MARS_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "S5Mars_data"))
CLASSES = ["sky", "ridge", "soil", "sand", "bedrock", "rock", "rover", "trace", "hole"]
NUM_CLASSES = len(CLASSES)
IGNORE_INDEX = 255
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

def norm_stats(data_cfg):
    # Normalization from a data config for ablation studies, ImageNet stats if it has none
    return {"mean": tuple(data_cfg.get("mean", IMAGENET_MEAN)), "std": tuple(data_cfg.get("std", IMAGENET_STD))}

def load_label(mask_path):
    raw = torch.from_numpy(np.array(Image.open(mask_path))).long()
    return torch.where(raw == 0, IGNORE_INDEX, raw - 1)

class RandomScale(v2.Transform):
    def __init__(self, scale_range=(0.5, 2.0)):
        super().__init__()
        self.scale_range = scale_range

    def make_params(self, flat_inputs):
        h, w = v2.query_size(flat_inputs)
        s = torch.empty(1).uniform_(*self.scale_range).item()
        return {"size": [round(h * s), round(w * s)]}

    def transform(self, inpt, params):
        return self._call_kernel(v2.functional.resize, inpt, params["size"])

def train_transform(scale_range=(0.5, 2.0), crop=512, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    return v2.Compose([
        RandomScale(scale_range),
        v2.RandomCrop(crop, pad_if_needed=True, fill={tv_tensors.Image: 0, tv_tensors.Mask: IGNORE_INDEX}),
        v2.RandomHorizontalFlip(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean, std),
    ])

def eval_transform(crop=1024, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    # crop=None keeps the whole image (sizes vary, so use batch size 1). for ablation.
    return v2.Compose(([v2.CenterCrop(crop)] if crop else []) + [
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean, std), #changed hardcoded imagenet stats. for ablation.
    ])

# https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html
def resolve_train_label_dir(root, train_label_dir=None, label_dir=None):
    root = os.path.abspath(os.path.expanduser(os.fspath(root)))

    def resolve(value):
        if value is None or os.fspath(value) == "":
            return None
        value = os.path.expandvars(os.path.expanduser(os.fspath(value)))
        if os.path.isabs(value):
            return os.path.normpath(value)
        under_root = os.path.abspath(os.path.join(root, value))
        from_cwd = os.path.abspath(value)
        if os.path.isdir(under_root) and os.path.isdir(from_cwd):
            if not os.path.samefile(under_root, from_cwd):
                raise ValueError(f"Ambiguous label directory {value!r}; use an absolute path")
        return from_cwd if os.path.isdir(from_cwd) and not os.path.isdir(under_root) else under_root

    canonical, alias = resolve(train_label_dir), resolve(label_dir)
    if canonical is not None and alias is not None:
        if os.path.normcase(os.path.realpath(canonical)) != os.path.normcase(os.path.realpath(alias)):
            raise ValueError("train_label_dir and label_dir refer to different directories")
    return canonical if canonical is not None else alias


class S5MarsDataset(Dataset):
    def __init__(self, split, transform=None, root=DATA_ROOT, limit=None, train_label_dir=None, label_dir=None):
        with open(os.path.join(root, "split", split + ".json")) as f:
            self.ids = json.load(f)[:limit]  # e.g. "easy/0271MR..._DXXX"
        self.root = root
        self.transform = transform
        self.train_label_dir = resolve_train_label_dir(root, train_label_dir, label_dir) if split == "train" else None
        self.label_dir = self.train_label_dir or "labels"

    def label_path(self, idx):
        label_root = self.train_label_dir or os.path.join(self.root, "labels")
        return os.path.join(label_root, self.ids[idx] + ".png")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root, "images", self.ids[idx] + ".jpg")
        mask_path = self.label_path(idx)

        # debug with claude
        image = tv_tensors.Image(decode_image(img_path, mode=ImageReadMode.RGB))           # (3,H,W) uint8
        label = tv_tensors.Mask(load_label(mask_path))     # (H,W) 0–8, 255

        if self.transform:
            image, label = self.transform(image, label)  # same crop/flip applied to both
        return image, label, self.ids[idx]

def get_dataloaders(batch: int = 8, eval_batch: int = 4, num_workers: int = 4, root=DATA_ROOT,
                    scale_range=(0.5, 2.0), pin_memory=False, eval_crop=1024,
                    mean=IMAGENET_MEAN, std=IMAGENET_STD, train_label_dir=None, label_dir=None):
    training_data = S5MarsDataset("train", train_transform(scale_range, mean=mean, std=std), root,
                                  train_label_dir=train_label_dir, label_dir=label_dir)
    val_data = S5MarsDataset("val", eval_transform(eval_crop, mean, std), root)
    test_data = S5MarsDataset("test", eval_transform(eval_crop, mean, std), root)

    loader_args = dict(num_workers=num_workers, pin_memory=pin_memory, persistent_workers=num_workers > 0)
    train_dataloader = DataLoader(training_data, batch_size=batch, shuffle=True, drop_last=True, **loader_args)
    val_dataloader = DataLoader(val_data, batch_size=eval_batch, shuffle=False, **loader_args)
    test_dataloader = DataLoader(test_data, batch_size=eval_batch, shuffle=False, **loader_args)

    return train_dataloader, val_dataloader, test_dataloader
