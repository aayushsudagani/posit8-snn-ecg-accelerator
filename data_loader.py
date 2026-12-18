"""
data_loader.py — MIT-BIH Arrhythmia Dataset Preprocessing & Data Pipeline
========================================================================
Implements:
1. Automated extraction of mit-bih-arrhythmia-database-1.0.0.zip.
2. 2nd-order Butterworth bandpass filter (0.5 Hz - 40 Hz) using zero-phase filtfilt.
3. R-peak window extraction (250 samples: 100 before, 150 after R-peak).
4. Normalization of each beat window to [0, 1].
5. Mapping annotations to AAMI 5 classes:
   - N (Normal): N, L, R, e, j  -> 0
   - S (SVEB):   A, a, J, S     -> 1
   - V (VEB):    V, E           -> 2
   - F (Fusion): F              -> 3
   - Q (Unknown): /, f, Q       -> 4
6. Strict patient-level (inter-patient) split, de Chazal et al. 2004:
   - DS1 (22 records) is used for training AND validation. A few DS1 patients
     (VAL_RECORDS) are held out as a patient-level validation set, which is used
     for early stopping / LR scheduling / checkpoint selection.
   - DS2 (22 records) is the TEST set. It must only be used ONCE, for the final
     report. It is never used for any training decision.
7. RR-interval features (optional, `use_rr=True`):
   pre-RR, post-RR and local-average RR (normalised by the running mean RR of
   the patient) plus the pre-RR / local-RR ratio, thermometer-coded into
   4 x 10 = 40 extra binary inputs (input_dim 290). These are the standard
   features needed to detect supraventricular (S) beats inter-patient.
8. Caching to disk and PyTorch DataLoader generation with class-balanced sampling.
"""

import os
import zipfile
from pathlib import Path

import numpy as np
from scipy import signal
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_ROOT / 'data'
DEFAULT_ZIP_PATH = PROJECT_ROOT / 'mit-bih-arrhythmia-database-1.0.0.zip'

# AAMI DS1 and DS2 Patient Records
DS1_RECORDS = [
    '101', '106', '108', '109', '112', '114', '115', '116', '118', '119',
    '122', '124', '201', '203', '205', '207', '208', '209', '215', '220',
    '223', '230'
]

DS2_RECORDS = [
    '100', '103', '105', '111', '113', '117', '121', '123', '200', '202',
    '210', '212', '213', '214', '219', '221', '222', '228', '231', '232',
    '233', '234'
]

# Patient-level validation subset of DS1 (~17% of DS1 beats).
# Chosen so that the validation set contains S, V and F beats:
#   118: S 96, V 16 | 124: S 31, V 47, F 5 | 205: V 71, F 11 | 223: S 73, V 473, F 14
# Record 208 (373 of the 415 F beats in DS1) and 209 (383 S beats) are kept in training.
VAL_RECORDS = ['118', '124', '205', '223']

# AAMI 5-Class Mapping Table
AAMI_MAPPING = {
    # Class N: Normal Beat
    'N': 0, 'L': 0, 'R': 0, 'e': 0, 'j': 0,
    # Class S: Supraventricular Ectopic Beat
    'A': 1, 'a': 1, 'J': 1, 'S': 1,
    # Class V: Ventricular Ectopic Beat
    'V': 2, 'E': 2,
    # Class F: Fusion Beat
    'F': 3,
    # Class Q: Unknown / Paced Beat
    '/': 4, 'f': 4, 'Q': 4
}

# Every annotation symbol that marks a heartbeat (used for RR-interval computation,
# including beats that are not mapped to an AAMI class, e.g. 'B', 'n', 'r', '?').
BEAT_SYMBOLS = set('NLRBAaJSVrFejnE/fQ?')

CLASS_NAMES = ['N', 'S', 'V', 'F', 'Q']
NUM_RR_FEATURES = 4
RR_BINS = 10          # thermometer code: each RR feature -> 10 binary input neurons
CACHE_VERSION = 'v2'   # v2 caches also store record ids + RR features


def bandpass_filter(data: np.ndarray, lowcut: float = 0.5, highcut: float = 40.0, fs: float = 360.0, order: int = 2) -> np.ndarray:
    """
    Applies a zero-phase 2nd-order Butterworth bandpass filter.
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    filtered = signal.filtfilt(b, a, data)
    return filtered


def normalize_window(window: np.ndarray) -> np.ndarray:
    """
    Normalizes window to [0, 1]. Protects against division by zero.
    """
    min_val = np.min(window)
    max_val = np.max(window)
    if max_val - min_val > 1e-6:
        return (window - min_val) / (max_val - min_val)
    return np.zeros_like(window)


def extract_database_zip(zip_path=DEFAULT_ZIP_PATH, extract_dir=DEFAULT_DATA_DIR / 'mitbih'):
    """
    Extracts MIT-BIH zip archive to target directory if not already extracted.
    """
    zip_path, extract_dir = str(zip_path), str(extract_dir)
    # Check if already extracted
    if os.path.exists(extract_dir):
        if any(f.endswith('.hea') for f in os.listdir(extract_dir)):
            return extract_dir
        for d in os.listdir(extract_dir):
            sub = os.path.join(extract_dir, d)
            if os.path.isdir(sub) and any(f.endswith('.hea') for f in os.listdir(sub)):
                return sub

    os.makedirs(extract_dir, exist_ok=True)
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Database zip file not found at {zip_path}")

    print(f"Extracting {zip_path} to {extract_dir}...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(extract_dir)

    # Locate the folder containing the .hea files
    subdirs = [os.path.join(extract_dir, d) for d in os.listdir(extract_dir) if os.path.isdir(os.path.join(extract_dir, d))]
    for sd in subdirs:
        if any(f.endswith('.hea') for f in os.listdir(sd)):
            return sd
    return extract_dir


def compute_rr_features(all_beat_samples: np.ndarray, beat_idx: int, fs: float = 360.0, local_n: int = 10) -> np.ndarray:
    """
    RR-interval features for the beat at position `beat_idx` in the list of ALL
    beat annotations of a record (causal except post-RR, which needs one beat of
    look-ahead — standard in the literature).

    Returns 4 features, each scaled to roughly [0, 1] (1.0 RR ratio -> 0.5):
      0: pre-RR   / running-mean RR
      1: post-RR  / running-mean RR
      2: local-avg RR (last `local_n` beats) / running-mean RR
      3: pre-RR   / local-avg RR
    """
    r = all_beat_samples
    rr = np.diff(r) / fs  # rr[k] = interval between beat k and k+1
    n = len(r)

    pre = rr[beat_idx - 1] if beat_idx >= 1 else (rr[0] if len(rr) else 1.0)
    post = rr[beat_idx] if beat_idx < n - 1 else pre
    past = rr[max(0, beat_idx - local_n):beat_idx] if beat_idx >= 1 else np.array([pre])
    local = float(np.mean(past)) if len(past) else pre
    running = float(np.mean(rr[:beat_idx])) if beat_idx >= 1 else pre

    eps = 1e-6
    feats = np.array([
        pre / (running + eps),
        post / (running + eps),
        local / (running + eps),
        pre / (local + eps),
    ], dtype=np.float32)
    # A ratio of 1.0 maps to 0.5; ratios in [0, 2] map to [0, 1].
    return np.clip(feats / 2.0, 0.0, 1.0)


def process_record(rec_name: str, base_dir: str, window_size: int = 250, pre_r: int = 100):
    """
    Loads and preprocesses a single MIT-BIH record using wfdb.
    Returns:
        beats:  (N_beats, 250) array of normalized heartbeat windows
        labels: (N_beats,) array of AAMI class integers (0..4)
        rr:     (N_beats, 4) array of RR-interval features (see compute_rr_features)
    """
    import wfdb
    rec_path = os.path.join(base_dir, rec_name)

    # Read record signal (channel 0: MLII is standard lead)
    record = wfdb.rdrecord(rec_path)
    signal_raw = record.p_signal[:, 0]
    fs = float(record.fs)

    # Apply bandpass filter
    filtered_signal = bandpass_filter(signal_raw, lowcut=0.5, highcut=40.0, fs=fs)

    # Read annotations; keep only heartbeat annotations for RR computation
    annotation = wfdb.rdann(rec_path, 'atr')
    beat_pairs = [(s, sym) for s, sym in zip(annotation.sample, annotation.symbol) if sym in BEAT_SYMBOLS]
    beat_samples = np.array([p[0] for p in beat_pairs], dtype=np.int64)

    beats, labels, rr_feats = [], [], []
    post_r = window_size - pre_r

    for k, (r_idx, sym) in enumerate(beat_pairs):
        if sym in AAMI_MAPPING:
            start = r_idx - pre_r
            end = r_idx + post_r
            if start >= 0 and end <= len(filtered_signal):
                segment = filtered_signal[start:end]
                beats.append(normalize_window(segment))
                labels.append(AAMI_MAPPING[sym])
                rr_feats.append(compute_rr_features(beat_samples, k, fs=fs))

    if len(beats) == 0:
        return (np.empty((0, window_size), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
                np.empty((0, NUM_RR_FEATURES), dtype=np.float32))

    return (np.array(beats, dtype=np.float32),
            np.array(labels, dtype=np.int64),
            np.array(rr_feats, dtype=np.float32))


def load_dataset_split(
    records_list,
    base_dir: str,
    cache_file: str,
    force_reprocess: bool = False
):
    """
    Loads and processes all records in records_list, with disk caching.
    Returns dict with 'X' (N,250), 'y' (N,), 'rr' (N,4), 'rec' (N,) record ids.
    """
    cache_file = str(cache_file)
    if os.path.exists(cache_file) and not force_reprocess:
        print(f"Loading cached preprocessed data from {cache_file}...")
        data = np.load(cache_file)
        return {k: data[k] for k in ('X', 'y', 'rr', 'rec')}

    all_beats, all_labels, all_rr, all_rec = [], [], [], []

    print(f"Processing {len(records_list)} records from {base_dir}...")
    for rec in records_list:
        beats, labels, rr = process_record(rec, base_dir)
        all_beats.append(beats)
        all_labels.append(labels)
        all_rr.append(rr)
        all_rec.append(np.full(len(labels), int(rec), dtype=np.int32))
        print(f"  Record {rec}: {len(beats)} valid AAMI beats | classes {np.bincount(labels, minlength=5)}")

    out = {
        'X': np.concatenate(all_beats, axis=0),
        'y': np.concatenate(all_labels, axis=0),
        'rr': np.concatenate(all_rr, axis=0),
        'rec': np.concatenate(all_rec, axis=0),
    }
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    np.savez_compressed(cache_file, **out)
    print(f"Saved processed data to {cache_file}: Total beats = {len(out['X'])}")
    return out


def rr_thermometer(rr: np.ndarray, bins: int = RR_BINS) -> np.ndarray:
    """
    Thermometer (population) code for the RR features: feature value v in [0, 1]
    -> `bins` inputs, input k = 1 if v > (k + 0.5) / bins. A single rate-coded
    input per RR feature carries only ~5 spike-count levels and is drowned out by
    the 250 beat-shape inputs; the thermometer code makes timing information
    salient to the network.
    """
    thresholds = (np.arange(bins) + 0.5) / bins
    return (rr[:, :, None] > thresholds[None, None, :]).reshape(len(rr), -1).astype(np.float32)


def build_features(split: dict, use_rr: bool) -> np.ndarray:
    """Model input: 250-sample beat, optionally followed by the thermometer-coded RR features."""
    if use_rr:
        return np.concatenate([split['X'], rr_thermometer(split['rr'])], axis=1).astype(np.float32)
    return split['X'].astype(np.float32)


def input_dim_for(use_rr: bool) -> int:
    return 250 + (NUM_RR_FEATURES * RR_BINS if use_rr else 0)


def load_splits(
    data_dir=DEFAULT_DATA_DIR,
    zip_path=DEFAULT_ZIP_PATH,
    force_reprocess: bool = False,
    use_rr: bool = False,
    val_records=None,
    verbose: bool = True,
):
    """
    Returns {'train': (X, y), 'val': (X, y), 'test': (X, y)} as numpy arrays.
    train/val are patient-disjoint subsets of DS1; test is DS2.
    """
    if val_records is None:
        val_records = VAL_RECORDS
    val_ids = set(int(r) for r in val_records)
    assert val_ids.issubset(set(int(r) for r in DS1_RECORDS)), "Validation records must come from DS1"

    data_dir = Path(data_dir)
    raw_dir = extract_database_zip(zip_path, data_dir / 'mitbih')
    processed_dir = data_dir / 'processed'
    ds1 = load_dataset_split(DS1_RECORDS, raw_dir, processed_dir / f'ds1_{CACHE_VERSION}.npz', force_reprocess)
    ds2 = load_dataset_split(DS2_RECORDS, raw_dir, processed_dir / f'ds2_{CACHE_VERSION}.npz', force_reprocess)

    is_val = np.isin(ds1['rec'], list(val_ids))
    train = {k: v[~is_val] for k, v in ds1.items()}
    val = {k: v[is_val] for k, v in ds1.items()}

    splits = {
        'train': (build_features(train, use_rr), train['y']),
        'val': (build_features(val, use_rr), val['y']),
        'test': (build_features(ds2, use_rr), ds2['y']),
    }
    if verbose:
        print("\nDataset Summary (AAMI inter-patient split):")
        print(f"  Train (DS1 minus val patients): {len(splits['train'][1])} beats | {np.bincount(splits['train'][1], minlength=5)}")
        print(f"  Val   (DS1 patients {sorted(val_records)}): {len(splits['val'][1])} beats | {np.bincount(splits['val'][1], minlength=5)}")
        print(f"  Test  (DS2, report only):        {len(splits['test'][1])} beats | {np.bincount(splits['test'][1], minlength=5)}")
        print(f"  Input features: {input_dim_for(use_rr)} ({'beat + RR' if use_rr else 'beat only'})")
    return splits


class ECGDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(np.ascontiguousarray(X)).float()
        self.y = torch.from_numpy(np.ascontiguousarray(y)).long()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_balanced_sampler(y: np.ndarray, power: float = 1.0) -> WeightedRandomSampler:
    """
    WeightedRandomSampler for minority classes.
    power=1.0 -> fully balanced over N/S/V/F (default, as before)
    power=0.5 -> square-root balancing (softer; less repetition of rare beats)
    Classes with fewer than 50 training beats (Q has 8) are NOT up-weighted:
    repeating 8 beats thousands of times only teaches noise.
    """
    class_counts = np.bincount(y, minlength=5).astype(np.float64)
    class_weights = 1.0 / np.power(np.maximum(class_counts, 1.0), power)
    class_weights[class_counts < 50] = class_weights[np.argmax(class_counts)]
    sample_weights = class_weights[y]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(y),
        replacement=True
    )


def make_loader(X, y, batch_size: int, train: bool = False, balanced_sampling: bool = False, balance_power: float = 1.0):
    ds = ECGDataset(X, y)
    if train and balanced_sampling:
        return DataLoader(ds, batch_size=batch_size, sampler=get_balanced_sampler(y, balance_power))
    return DataLoader(ds, batch_size=batch_size, shuffle=train)


def get_data_loaders(
    batch_size: int = 64,
    balanced_sampling: bool = True,
    zip_path=DEFAULT_ZIP_PATH,
    data_dir=DEFAULT_DATA_DIR,
    force_reprocess: bool = False,
    use_rr: bool = False,
    val_records=None,
    balance_power: float = 1.0,
):
    """
    High-level factory.
    Returns: train_loader, val_loader, test_loader, splits
      - train_loader: DS1 minus validation patients (optionally class-balanced)
      - val_loader:   held-out DS1 patients -> use for ALL model selection
      - test_loader:  DS2 -> use only for the final reported numbers
      - splits:       dict of numpy arrays {'train','val','test'} -> (X, y)
    """
    splits = load_splits(data_dir, zip_path, force_reprocess, use_rr, val_records)
    train_loader = make_loader(*splits['train'], batch_size, train=True,
                               balanced_sampling=balanced_sampling, balance_power=balance_power)
    val_loader = make_loader(*splits['val'], batch_size)
    test_loader = make_loader(*splits['test'], batch_size)
    return train_loader, val_loader, test_loader, splits


def get_test_loader(batch_size: int = 256, use_rr: bool = False, data_dir=DEFAULT_DATA_DIR, zip_path=DEFAULT_ZIP_PATH):
    """Convenience: DS2 test loader only (for evaluation scripts)."""
    splits = load_splits(data_dir, zip_path, use_rr=use_rr, verbose=False)
    return make_loader(*splits['test'], batch_size)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Load and preprocess MIT-BIH Arrhythmia Dataset")
    parser.add_argument('--force', action='store_true', help="Force re-processing from raw records even if cache exists")
    parser.add_argument('--batch-size', type=int, default=256, help="Batch size for DataLoaders")
    parser.add_argument('--rr', action='store_true', help="Append RR-interval features")
    args = parser.parse_args()

    print("Executing data_loader.py pipeline...")
    get_data_loaders(batch_size=args.batch_size, force_reprocess=args.force, use_rr=args.rr)
    print("Data loading completed successfully.")
