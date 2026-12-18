"""
data_loader.py — Phase 2 Data Pipeline with SMOTE Data Balancing
===============================================================
Implements:
1. Same inter-patient split as phase 1 (re-uses ../../data_loader.py):
   - train: DS1 minus the validation patients
   - val:   held-out DS1 patients -> used for ALL model selection
   - test:  DS2 -> used once, for the final report
2. SMOTE applied to the TRAIN split only (never to val or test).
3. Optional RR-interval features (use_rr=True).
4. Caching of the SMOTE-augmented training set.
"""

import os
import sys
import hashlib
import importlib.util
from pathlib import Path
root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

try:
    from modules.smote import SMOTE
    import config
except ImportError:
    from smote import SMOTE
    import config


def _load_project_data_loader():
    """Import ECG_NEURO/data_loader.py by path (avoids clashing with this module's name)."""
    path = config.BASE_DIR.parent / 'data_loader.py'
    spec = importlib.util.spec_from_file_location('ecg_project_data_loader', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_project_dl = _load_project_data_loader()
input_dim_for = _project_dl.input_dim_for


class ECGDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(np.ascontiguousarray(X)).float()
        self.y = torch.from_numpy(np.ascontiguousarray(y)).long()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_phase2_data_loaders(
    batch_size: int = config.BATCH_SIZE,
    use_smote: bool = config.USE_SMOTE,
    smote_target_counts: dict = config.SMOTE_TARGET_COUNTS,
    force_reprocess: bool = False,
    use_rr: bool = config.USE_RR,
    val_records=None,
):
    """
    Returns: train_loader, val_loader, test_loader, splits
    splits = {'train': (X, y) [after SMOTE], 'val': (X, y), 'test': (X, y)}
    """
    splits = _project_dl.load_splits(
        data_dir=config.DATA_DIR, zip_path=config.ZIP_PATH,
        force_reprocess=force_reprocess, use_rr=use_rr, val_records=val_records)
    X_train, y_train = splits['train']

    if use_smote:
        key = f"{sorted(smote_target_counts.items())}|rr={use_rr}|val={sorted(val_records or _project_dl.VAL_RECORDS)}"
        tag = hashlib.md5(key.encode()).hexdigest()[:8]
        smote_cache = config.PROCESSED_DATA_DIR / f'train_smote_{tag}.npz'
        if smote_cache.exists() and not force_reprocess:
            print(f"Loading cached SMOTE-balanced training data from {smote_cache}...")
            d = np.load(smote_cache)
            X_train, y_train = d['X'], d['y']
        else:
            print("Applying SMOTE oversampling to the TRAIN split only...")
            smote = SMOTE(k_neighbors=config.SMOTE_K_NEIGHBORS, random_state=42)
            X_train, y_train = smote.fit_resample(X_train, y_train, target_counts=smote_target_counts)
            os.makedirs(smote_cache.parent, exist_ok=True)
            np.savez_compressed(smote_cache, X=X_train, y=y_train)
            print(f"Saved SMOTE-augmented dataset to {smote_cache}")
        splits['train'] = (X_train, y_train)

    train_loader = DataLoader(ECGDataset(*splits['train']), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(ECGDataset(*splits['val']), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(ECGDataset(*splits['test']), batch_size=batch_size, shuffle=False)

    if use_smote:
        print(f"  Train after SMOTE: {len(splits['train'][1])} beats | {np.bincount(splits['train'][1], minlength=5)}")
    return train_loader, val_loader, test_loader, splits


if __name__ == '__main__':
    print("Testing Phase 2 Data Loader with SMOTE...")
    tr, va, te, splits = get_phase2_data_loaders(batch_size=128, use_smote=True)
    x, y = next(iter(tr))
    print(f"Batch sample X shape: {tuple(x.shape)}, y shape: {tuple(y.shape)}")
