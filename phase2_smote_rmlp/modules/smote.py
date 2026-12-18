"""
smote.py — Synthetic Minority Over-sampling Technique (SMOTE)
=============================================================
Implements standalone SMOTE for high-dimensional ECG time-series signals
using scikit-learn's NearestNeighbors, without external imblearn dependencies.

Features:
- Handles extreme minority classes gracefully (e.g. Class Q with only 8 samples).
- Supports arbitrary target sample counts per class.
- Generates realistic intermediate cardiac waveforms via linear feature interpolation.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors
from typing import Dict, Union, Optional


class SMOTE:
    """
    Synthetic Minority Over-sampling Technique (SMOTE) for ECG Signals.
    """
    def __init__(self, k_neighbors: int = 5, random_state: int = 42):
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    def fit_resample(
        self,
        X: np.ndarray,
        y: np.ndarray,
        target_counts: Optional[Union[str, Dict[int, int]]] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Applies SMOTE to balance minority classes in (X, y).
        Args:
            X: Input ECG windows of shape (N, window_len)
            y: Class labels of shape (N,)
            target_counts:
                - None or 'auto': Upsample all minority classes to match majority class.
                - Dict[int, int]: Target sample count for each class {class_id: count}.
        Returns:
            X_resampled: Augmented ECG signals array
            y_resampled: Augmented labels array
        """
        rng = np.random.RandomState(self.random_state)
        classes, current_counts = np.unique(y, return_counts=True)
        counts_dict = dict(zip(classes, current_counts))
        majority_count = max(current_counts)

        # Resolve target counts
        if target_counts is None or target_counts == 'auto' or target_counts == 'balanced':
            resolved_targets = {c: majority_count for c in classes}
        elif isinstance(target_counts, dict):
            resolved_targets = {c: target_counts.get(c, counts_dict.get(c, 0)) for c in classes}
        else:
            raise ValueError(f"Unsupported target_counts format: {target_counts}")

        X_resampled_list = []
        y_resampled_list = []

        print("\n--- SMOTE Data Balancing Pipeline ---")
        for c in classes:
            X_c = X[y == c]
            n_curr = len(X_c)
            n_target = resolved_targets.get(c, n_curr)
            n_needed = max(0, n_target - n_curr)

            X_resampled_list.append(X_c)
            y_resampled_list.append(np.full(n_curr, c, dtype=y.dtype))

            if n_needed == 0:
                print(f"  Class {c}: {n_curr} samples (no oversampling needed)")
                continue

            print(f"  Class {c}: generating {n_needed} synthetic beats (target: {n_target}, original: {n_curr})...")

            # Handle small sample sizes (e.g. Class Q with <= 5 samples)
            k_eff = min(self.k_neighbors, n_curr - 1)

            if k_eff < 1:
                # If only 1 sample exists, jitter with tiny Gaussian noise
                noise = rng.normal(0, 0.01, size=(n_needed, X_c.shape[1]))
                X_synth = np.tile(X_c, (n_needed, 1)) + noise
                X_synth = np.clip(X_synth, 0.0, 1.0)
            else:
                # Standard SMOTE with k-nearest neighbors
                nn = NearestNeighbors(n_neighbors=k_eff + 1, algorithm='auto')
                nn.fit(X_c)
                # kneighbors returns indices including the point itself at index 0
                indices = nn.kneighbors(X_c, return_distance=False)

                # Select base points uniformly at random with replacement
                base_indices = rng.choice(n_curr, size=n_needed, replace=True)
                # Select one of the k-nearest neighbors (indices 1 to k_eff)
                neighbor_slots = rng.randint(1, k_eff + 1, size=n_needed)
                chosen_neighbors = indices[base_indices, neighbor_slots]

                # Random interpolation weight lambda in [0, 1]
                lambdas = rng.uniform(0.0, 1.0, size=(n_needed, 1)).astype(np.float32)

                # Synthetic sample = x_base + lambda * (x_neighbor - x_base)
                X_base = X_c[base_indices]
                X_neighbor = X_c[chosen_neighbors]
                X_synth = X_base + lambdas * (X_neighbor - X_base)
                X_synth = np.clip(X_synth, 0.0, 1.0)

            X_resampled_list.append(X_synth.astype(np.float32))
            y_resampled_list.append(np.full(n_needed, c, dtype=y.dtype))

        X_resampled = np.concatenate(X_resampled_list, axis=0)
        y_resampled = np.concatenate(y_resampled_list, axis=0)

        # Shuffle the resampled dataset
        shuffle_idx = rng.permutation(len(X_resampled))
        X_resampled = X_resampled[shuffle_idx]
        y_resampled = y_resampled[shuffle_idx]

        print("--- SMOTE Complete ---")
        for c in classes:
            print(f"  Class {c}: {counts_dict[c]} -> {np.sum(y_resampled == c)} beats")
        print(f"  Total Training Beats: {len(X)} -> {len(X_resampled)}\n")

        return X_resampled, y_resampled


if __name__ == '__main__':
    # Quick standalone test
    print("Testing SMOTE standalone...")
    dummy_X = np.random.rand(100, 250).astype(np.float32)
    dummy_y = np.array([0]*80 + [1]*10 + [2]*8 + [3]*2)
    smote = SMOTE(k_neighbors=3, random_state=42)
    X_bal, y_bal = smote.fit_resample(dummy_X, dummy_y, target_counts={0: 80, 1: 50, 2: 50, 3: 50})
    print(f"Output shape: {X_bal.shape}, Labels: {np.bincount(y_bal)}")
    assert len(X_bal) == 80 + 50 + 50 + 50
    print("SMOTE standalone test passed!")
