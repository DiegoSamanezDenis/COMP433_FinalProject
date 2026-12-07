from typing import Optional, Tuple, Union

import numpy as np
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms

from .data import CIFAR_MEAN, CIFAR_STD


def get_cifar_augmentation(enabled: bool = True) -> transforms.Compose:
    if not enabled:
        return transforms.Compose([])
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
    ])


class CIFAR10Dataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        labels: Optional[np.ndarray] = None,
        augment: bool = False,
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
