"""
Utility functions for flux sampling project.
"""

import numpy as np
import pandas as pd
from typing import Dict, List


def knockout_confusion_matrix(data: pd.DataFrame, thresh: float = 0.5,
                              score: str = 'score', column: str = 'knockout_name') -> np.ndarray:
    """
    Calculate confusion matrix using majority voting per knockout.

    Args:
        data: DataFrame with predictions
        thresh: Threshold for classification
        score: Column name for prediction scores
        column: Column name for knockout identifiers

    Returns:
        Confusion matrix [[TP, FP], [FN, TN]]
    """
    tp, fp, tn, fn = [], [], [], []

    for k in data[column].unique():
        k_data = data[data[column] == k]
        mean_pred_score = k_data[score].mean()

        if score == 'pred_proba_0':
            cond = mean_pred_score < thresh
        else:
            cond = mean_pred_score > thresh

        if cond:
            if k_data.true_label.mean() == 1:
                tp.append(k)
            else:
                fp.append(k)
        else:
            if k_data.true_label.mean() == 0:
                tn.append(k)
            else:
                fn.append(k)

    # Confusion matrix
    TP = len(tp)
    FP = len(fp)
    FN = len(fn)
    TN = len(tn)

    confusion_matrix = np.array([[TP, FP], [FN, TN]])
    return confusion_matrix


def calculate_knockout_accuracy(data: pd.DataFrame, thresh: float = 0.5,
                                score: str = 'score', column: str = 'knockout_name') -> float:
    """
    Calculate knockout-level accuracy using majority voting.

    Args:
        data: DataFrame with predictions
        thresh: Threshold for classification
        score: Column name for prediction scores
        column: Column name for knockout identifiers

    Returns:
        Accuracy score
    """
    confusion_mat = knockout_confusion_matrix(data, thresh, score, column)
    TP, FP = confusion_mat[0]
    FN, TN = confusion_mat[1]

    # Calculate accuracy
    total = TP + FP + FN + TN
    if total == 0:
        return 0.0

    accuracy = (TP + TN) / total
    return accuracy


def load_npz_data(file_path: str) -> Dict[str, np.ndarray]:
    """
    Load NPZ data file.

    Args:
        file_path: Path to NPZ file

    Returns:
        Dictionary with keys 'x', 'y', 'z'
    """
    data = np.load(file_path)
    return {
        'x': data['x'],
        'y': data['y'],
        'z': data['z']
    }


def get_data_statistics(essential_data: Dict, nonessential_data: Dict) -> Dict:
    """
    Get statistics about the dataset.

    Args:
        essential_data: Essential gene data
        nonessential_data: Non-essential gene data

    Returns:
        Dictionary with statistics
    """
    n_essential_genes = len(set(essential_data['z']))
    n_nonessential_genes = len(set(nonessential_data['z']))
    n_essential_samples = len(essential_data['x'])
    n_nonessential_samples = len(nonessential_data['x'])
    n_features = essential_data['x'].shape[1]

    return {
        'n_essential_genes': n_essential_genes,
        'n_nonessential_genes': n_nonessential_genes,
        'n_total_genes': n_essential_genes + n_nonessential_genes,
        'n_essential_samples': n_essential_samples,
        'n_nonessential_samples': n_nonessential_samples,
        'n_total_samples': n_essential_samples + n_nonessential_samples,
        'n_features': n_features,
        'samples_per_gene': n_essential_samples / n_essential_genes if n_essential_genes > 0 else 0
    }


def print_data_summary(stats: Dict):
    """Print formatted data summary."""
    print("\n" + "="*60)
    print("Dataset Summary")
    print("="*60)
    print(f"Total genes: {stats['n_total_genes']}")
    print(f"  - Essential: {stats['n_essential_genes']}")
    print(f"  - Non-essential: {stats['n_nonessential_genes']}")
    print(f"\nTotal samples: {stats['n_total_samples']}")
    print(f"  - Essential: {stats['n_essential_samples']}")
    print(f"  - Non-essential: {stats['n_nonessential_samples']}")
    print(f"\nFeature dimension: {stats['n_features']}")
    print(f"Samples per gene: {stats['samples_per_gene']:.1f}")
    print("="*60 + "\n")
