from torchvision import transforms as T

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_transforms(train: bool, color_jitter: float = 0.4):
    if train:
        return T.Compose([
            T.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.75, 1.33)),
            T.RandomHorizontalFlip(0.5),
            T.RandomVerticalFlip(0.5),
            T.RandomRotation(20),
            T.ColorJitter(brightness=color_jitter, contrast=color_jitter,
                          saturation=color_jitter, hue=0.05),
            T.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10),
            T.ToTensor(),
            T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
            T.RandomErasing(p=0.3, scale=(0.02, 0.1), ratio=(0.3, 3.3), value="random"),
            T.Normalize(MEAN, STD),
        ])
    # Validation/test must be deterministic; do not randomly augment evaluation images.
    return T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])
