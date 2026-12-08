from typing import Optional, Tuple, Union

import numpy as np
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms

from .data import CIFAR_MEAN, CIFAR_STD


def get_cifar_augmentation(
    policy: Union[bool, str] = "crop_flip",
) -> transforms.Compose:
    if isinstance(policy, bool):
        policy = "crop_flip" if policy else "none"

    policies = {
        "none": [],
        "crop": [transforms.RandomCrop(32, padding=4)],
        "flip": [transforms.RandomHorizontalFlip()],
        "crop_flip": [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ],
        "crop_flip_color": [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.03,
            ),
        ],
    }
    if policy not in policies:
        raise ValueError(f"Unknown CIFAR augmentation policy: {policy}")
    return transforms.Compose(policies[policy])


class CIFAR10Dataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        labels: Optional[np.ndarray] = None,
        augment: Union[bool, str] = False,
    ) -> None:
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("images must have shape (N, 32, 32, 3)")
        if images.dtype != np.uint8:
            raise ValueError("images must use uint8 pixel values")
        if labels is not None and len(images) != len(labels):
            raise ValueError("images and labels must have the same length")

        self.images = images
        self.labels = labels
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            get_cifar_augmentation(augment),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ])

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(
        self, index: int
    ) -> Union[Tuple[Tensor, int], Tuple[Tensor]]:
        image = self.transform(self.images[index])
        if self.labels is None:
            return (image,)
        return image, int(self.labels[index])
