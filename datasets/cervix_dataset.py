from __future__ import annotations
import os
from pathlib import Path
from collections import Counter
from PIL import Image
from torch.utils.data import Dataset

CLASS5_TO_ID = {
    "0_NIML": 0, "0_NILM": 0, "1_ASC-US": 1, "2_LSIL": 2,
    "4_ASC-H": 3, "3_ASC-H": 3, "5_HSIL": 4,
}
CLASS5_NAMES = ["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL"]
CLASS3_NAMES = ["Superficial", "Intermediate", "Parabasal"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_position(folder_name: str):
    if "0_Superficial" in folder_name or "Superficial" in folder_name:
        return 0
    if "1_Intermediate" in folder_name or "Intermediate" in folder_name:
        return 1
    if "2_Parabasal" in folder_name or "Parabasal" in folder_name:
        return 2
    return None


class CervixDataset(Dataset):
    """Expected layout: split/5-class-folder/3-position-folder/image files."""
    def __init__(self, root: str, transform=None, strict: bool = True):
        self.root = Path(root)
        self.transform = transform
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset split directory does not exist: {self.root}")
        self.samples = []
        unknown_classes = set()
        for class5_dir in sorted(p for p in self.root.iterdir() if p.is_dir()):
            label5 = CLASS5_TO_ID.get(class5_dir.name)
            if label5 is None:
                unknown_classes.add(class5_dir.name)
                continue
            for class3_dir in sorted(p for p in class5_dir.iterdir() if p.is_dir()):
                label3 = parse_position(class3_dir.name)
                if label3 is None:
                    continue
                for image_path in sorted(class3_dir.iterdir()):
                    if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                        self.samples.append((image_path, label5, label3))
        if not self.samples:
            raise RuntimeError(f"No supported images found under {self.root}. Check directory names/layout.")
        if strict and unknown_classes:
            print(f"[Dataset warning] Ignored unrecognized 5-class folders: {sorted(unknown_classes)}")
        c5, c3 = Counter(s[1] for s in self.samples), Counter(s[2] for s in self.samples)
        print(f"[{self.root}] {len(self.samples)} images | 5-class={dict(sorted(c5.items()))} | 3-class={dict(sorted(c3.items()))}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label5, label3 = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return {
            "image": image,
            "class_5_label": label5,
            "class_3_label": label3,
            "image_path": str(path),
        }
