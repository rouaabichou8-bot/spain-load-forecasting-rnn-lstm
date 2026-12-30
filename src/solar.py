"""Load the ELPV solar cell images and split them by solar module."""
import numpy as np
from elpv_dataset.utils import load_dataset
from sklearn.model_selection import StratifiedGroupKFold


def load_solar(seed=42):
    """Return images, labels (1 = defective), module ids and the split of each image."""
    images, probs, _, modules = load_dataset(return_module_ids=True)
    labels = (probs >= 0.5).astype(int)

    # 5 folds grouped by module: 1 for test, 1 for validation, 3 for training
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(cv.split(images, labels, groups=modules))
    split = np.full(len(labels), "train", dtype=object)
    split[folds[0][1]] = "test"
    split[folds[1][1]] = "val"

    # No module may appear in two groups
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(modules[split == a]) & set(modules[split == b])
    return images, labels, modules, split