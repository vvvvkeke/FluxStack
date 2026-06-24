#!/usr/bin/env python3
"""
Train missing models (CNN, SVM, RandomForest, Transformer) on No-EC data.
Completes the ablation study by testing all models on low-quality data.
"""

import numpy as np
import pandas as pd
import os
import sys
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

# PyTorch imports
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available")

# XGBoost import
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# Transformer imports
try:
    from transformers import AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Transformers not available")


def load_no_ec_data(data_dir, essential_file, nonessential_file):
    """Load No-EC flux sampling data."""
    # Load experimental labels
    with open(essential_file, 'r') as f:
        essential_genes = set(line.strip() for line in f if line.strip())
    with open(nonessential_file, 'r') as f:
        nonessential_genes = set(line.strip() for line in f if line.strip())

    print(f"Experimental labels: {len(essential_genes)} essential, {len(nonessential_genes)} non-essential")

    # Load No-EC flux data
    try:
        essential_data = np.load(f"{data_dir}/synechocystis_1x_essential.npz")
        X_all = essential_data['x']
        z_all = essential_data['z']
    except:
        print(f"Error loading essential data from {data_dir}")
        return None, None, None

    try:
        nonessential_data = np.load(f"{data_dir}/synechocystis_1x_nonessential.npz")
        if nonessential_data['x'].shape[0] > 0:
            X_all = np.vstack([X_all, nonessential_data['x']])
            z_all = np.concatenate([z_all, nonessential_data['z']])
    except:
        pass

    print(f"Loaded flux data: {X_all.shape[0]} samples, {X_all.shape[1]} features")

    # Aggregate samples per gene
    unique_genes = np.unique(z_all)
    X_aggregated = []
    y_labels = []
    valid_genes = []

    for gene in unique_genes:
        gene_str = str(gene)
        mask = z_all == gene
        gene_samples = X_all[mask]
        gene_features = np.mean(gene_samples, axis=0)

        if gene_str in essential_genes:
            label = 0  # essential
        elif gene_str in nonessential_genes:
            label = 1  # non-essential
        else:
            continue

        X_aggregated.append(gene_features)
        y_labels.append(label)
        valid_genes.append(gene_str)

    X = np.array(X_aggregated)
    y = np.array(y_labels)

    print(f"Final dataset: {X.shape[0]} genes, {X.shape[1]} features")
    print(f"Label distribution: {np.bincount(y)}")

    return X, y, valid_genes


def evaluate_fold(y_true, y_pred, y_prob=None):
    """Evaluate single fold."""
    results = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        try:
            results['auc'] = roc_auc_score(y_true, y_prob)
        except:
            results['auc'] = 0.5
    return results


# ============== SVM ==============
def train_svm_fold(X_train, y_train, X_test, y_test):
    """Train SVM on single fold."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    return evaluate_fold(y_test, y_pred, y_prob)


# ============== Random Forest ==============
def train_rf_fold(X_train, y_train, X_test, y_test):
    """Train Random Forest on single fold."""
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return evaluate_fold(y_test, y_pred, y_prob)


# ============== CNN ==============
class CNNClassifier(nn.Module):
    """1D CNN for flux feature classification."""

    def __init__(self, input_dim, num_classes=2):
        super(CNNClassifier, self).__init__()

        self.conv1 = nn.Conv1d(1, 32, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(4)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(4)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool3 = nn.AdaptiveAvgPool1d(16)

        self.fc1 = nn.Linear(128 * 16, 64)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def train_cnn_fold(X_train, y_train, X_test, y_test, epochs=100, device='cpu'):
    """Train CNN on single fold."""
    if not TORCH_AVAILABLE:
        return None

    model = CNNClassifier(X_train.shape[1]).to(device)
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.LongTensor(y_train).to(device)
    X_test_t = torch.FloatTensor(X_test).to(device)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 20 == 0:
            scheduler.step(total_loss)

    model.eval()
    with torch.no_grad():
        logits = model(X_test_t)
        y_pred = torch.argmax(logits, dim=1).cpu().numpy()
        y_prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

    return evaluate_fold(y_test, y_pred, y_prob)


# ============== Transformer (Simple) ==============
class SimpleTransformer(nn.Module):
    """Simple Transformer for flux features."""

    def __init__(self, input_dim, num_classes=2, d_model=64, nhead=4, num_layers=2):
        super(SimpleTransformer, self).__init__()

        self.embedding = nn.Linear(1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        # x: (batch, features) -> (batch, features, 1) -> embed -> (batch, features, d_model)
        x = x.unsqueeze(-1)
        x = self.embedding(x)
        x = self.transformer(x)
        x = x.mean(dim=1)  # Global average pooling
        x = self.fc(x)
        return x


def train_transformer_fold(X_train, y_train, X_test, y_test, epochs=100, device='cpu'):
    """Train Transformer on single fold."""
    if not TORCH_AVAILABLE:
        return None

    model = SimpleTransformer(X_train.shape[1]).to(device)
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.LongTensor(y_train).to(device)
    X_test_t = torch.FloatTensor(X_test).to(device)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 20 == 0:
            scheduler.step(total_loss)

    model.eval()
    with torch.no_grad():
        logits = model(X_test_t)
        y_pred = torch.argmax(logits, dim=1).cpu().numpy()
        y_prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

    return evaluate_fold(y_test, y_pred, y_prob)


def run_5fold_cv(X, y, model_name, train_func, device='cpu'):
    """Run 5-fold cross-validation."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        print(f"  Fold {fold}: Training {model_name}...")

        if model_name == 'CNN' or model_name == 'Transformer':
            fold_results = train_func(X_train, y_train, X_test, y_test, device=device)
        else:
            fold_results = train_func(X_train, y_train, X_test, y_test)

        if fold_results is None:
            print(f"  Fold {fold}: Failed to train {model_name}")
            continue

        fold_results['fold'] = fold
        fold_results['model'] = model_name
        results.append(fold_results)

        print(f"  Fold {fold}: F1={fold_results['f1']:.4f}, AUC={fold_results['auc']:.4f}")

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Train missing models on No-EC data')
    parser.add_argument('--data_dir', default='./data/synechocystis_no_ec',
                        help='Directory with No-EC flux data')
    parser.add_argument('--essential_file', default='./Synechocystis sp/essential_genes.txt',
                        help='File with essential gene IDs')
    parser.add_argument('--nonessential_file', default='./Synechocystis sp/non_essential_genes.txt',
                        help='File with non-essential gene IDs')
    parser.add_argument('--output', default='./Synechocystis sp/no_ec_ablation',
                        help='Output directory')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'],
                        help='Device for PyTorch models')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    # Load data
    print("Loading No-EC data...")
    X, y, gene_ids = load_no_ec_data(args.data_dir, args.essential_file, args.nonessential_file)

    if X is None:
        print("Failed to load data")
        return

    # Run 5-fold CV for each model
    all_results = []

    print("\n" + "="*60)
    print("Training SVM on No-EC data...")
    print("="*60)
    svm_results = run_5fold_cv(X, y, 'SVM', train_svm_fold)
    all_results.extend(svm_results)

    print("\n" + "="*60)
    print("Training Random Forest on No-EC data...")
    print("="*60)
    rf_results = run_5fold_cv(X, y, 'RandomForest', train_rf_fold)
    all_results.extend(rf_results)

    if TORCH_AVAILABLE:
        print("\n" + "="*60)
        print("Training CNN on No-EC data...")
        print("="*60)
        cnn_results = run_5fold_cv(X, y, 'CNN', train_cnn_fold, device=args.device)
        all_results.extend(cnn_results)

        print("\n" + "="*60)
        print("Training Transformer on No-EC data...")
        print("="*60)
        transformer_results = run_5fold_cv(X, y, 'Transformer', train_transformer_fold, device=args.device)
        all_results.extend(transformer_results)

    # Save results
    results_df = pd.DataFrame(all_results)
    output_file = os.path.join(args.output, 'no_ec_missing_models_metrics_per_fold.csv')
    results_df.to_csv(output_file, index=False)
    print(f"\nResults saved to {output_file}")

    # Print summary
    print("\n" + "="*60)
    print("SUMMARY: 5-Fold Cross-Validation Results (No-EC Data)")
    print("="*60)

    for model in results_df['model'].unique():
        model_results = results_df[results_df['model'] == model]
        print(f"\n{model}:")
        print(f"  F1:        {model_results['f1'].mean():.4f} ± {model_results['f1'].std():.4f}")
        print(f"  AUC:       {model_results['auc'].mean():.4f} ± {model_results['auc'].std():.4f}")
        print(f"  Accuracy:  {model_results['accuracy'].mean():.4f} ± {model_results['accuracy'].std():.4f}")
        print(f"  Precision: {model_results['precision'].mean():.4f} ± {model_results['precision'].std():.4f}")
        print(f"  Recall:    {model_results['recall'].mean():.4f} ± {model_results['recall'].std():.4f}")


if __name__ == '__main__':
    main()
