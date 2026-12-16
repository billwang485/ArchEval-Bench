"""Load the retained CIFAR-10 split without requiring the isolated other split."""
from pathlib import Path
from torchvision.datasets import CIFAR10 as _CIFAR10
from torchvision.datasets.utils import check_integrity


class CIFAR10(_CIFAR10):
    def _check_integrity(self) -> bool:
        files = self.train_list if self.train else self.test_list
        return all(check_integrity(str(Path(self.root) / self.base_folder / name), digest)
                   for name, digest in files)
