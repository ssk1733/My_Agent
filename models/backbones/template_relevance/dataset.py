import misc
import numpy as np
import os
from scipy import sparse
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from typing import Optional, Tuple


def init_loader(args, dataset, batch_size: int, shuffle: bool = False):
    if args.local_rank != -1:
        sampler = DistributedSampler(dataset, shuffle=shuffle)
    else:
        sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)

    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=args.num_cores,
        pin_memory=True
    )

    return loader


class FingerprintDataset(Dataset):
    """
    Dataset class for fingerprint representation of products
    for template relevance prediction
    """
    def __init__(self, fp_file: str, label_file: str,
                 weight_file: Optional[str] = None):
        misc.log_rank_0(f"Loading pre-computed product fingerprints from {fp_file}")
        self.data = sparse.load_npz(fp_file)
        self.data = self.data.tocsr()

        misc.log_rank_0(f"Loading pre-computed target labels from {label_file}")
        self.labels = np.load(label_file)

        assert self.data.shape[0] == len(self.labels)




        self.weight_file = weight_file
        self.weights = None
        self.has_weights = False
        if weight_file is not None:
            self._load_weights(weight_file)

    def _load_weights(self, weight_file: str) -> None:
        if not os.path.exists(weight_file):
            misc.log_rank_0(f"{weight_file} not found, "
                            f"using weight 1.0 for all examples")
            self.weights = np.ones(len(self.labels), dtype=np.float32)
            return

        misc.log_rank_0(f"Loading pre-computed example weights from {weight_file}")
        weights = np.load(weight_file).astype(np.float32)
        assert len(weights) == len(self.labels), \
            f"{weight_file} has {len(weights)} weights for {len(self.labels)} examples"
        assert weights.sum() > 0, f"All weights in {weight_file} are zero"


        self.weights = weights / weights.mean()
        self.has_weights = not np.all(self.weights == 1.0)
        misc.log_rank_0(
            f"Weights after rescaling to mean 1: min {self.weights.min():.4f}, "
            f"max {self.weights.max():.4f}, "
            f"{np.sum(weights != 1.0)} of {len(weights)} raw weights not equal to 1.0"
        )

    def __getitem__(self, idx: int) -> Tuple:
        """
        Returns tuple of product fingerprint, label (template index),
        and the example weight if a weight file was given
        """
        fp = self.data[idx].toarray()
        label = self.labels[idx]

        if self.weight_file is None:
            return fp, label

        return fp, label, self.weights[idx]

    def __len__(self) -> int:
        return self.data.shape[0]
