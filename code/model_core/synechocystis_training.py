"""
Synechocystis gene essentiality prediction using multiple ML models.

Models: SVM, XGBoost, Random Forest, CNN, LSTM
Uses experimental labels (not model predictions) for training.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix,
                             roc_auc_score)
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Optional imports for deep learning
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available, CNN/LSTM models will be skipped")

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available, will be skipped")


def load_data_with_experimental_labels(data_dir, essential_file, nonessential_file):
    """
    Load flux sampling data and use experimental labels.

    Args:
        data_dir: Directory containing flux sampling data
        essential_file: File with essential gene IDs
        nonessential_file: File with non-essential gene IDs

    Returns:
        X: Feature matrix (aggregated per gene)
        y: Experimental labels (0=essential, 1=non-essential)
        gene_ids: Gene identifiers
    """
    # Load experimental labels
    with open(essential_file, 'r') as f:
        essential_genes = set(line.strip() for line in f if line.strip())
    with open(nonessential_file, 'r') as f:
        nonessential_genes = set(line.strip() for line in f if line.strip())

    print(f"Experimental labels: {len(essential_genes)} essential, {len(nonessential_genes)} non-essential")

    # Load flux sampling data
    essential_data = np.load(f"{data_dir}/synechocystis_1x_essential.npz")
    X_all = essential_data['x']
    z_all = essential_data['z']

    # Also try to load non-essential data if exists
    try:
        nonessential_data = np.load(f"{data_dir}/synechocystis_1x_nonessential.npz")
        if nonessential_data['x'].shape[0] > 0:
            X_all = np.vstack([X_all, nonessential_data['x']])
            z_all = np.concatenate([z_all, nonessential_data['z']])
    except:
        pass

    print(f"Loaded flux data: {X_all.shape[0]} samples, {X_all.shape[1]} features")

    # Aggregate samples per gene (mean of flux samples)
    unique_genes = np.unique(z_all)
    X_aggregated = []
    y_labels = []
    valid_genes = []

    for gene in unique_genes:
        gene_str = str(gene)
        mask = z_all == gene
        gene_samples = X_all[mask]

        # Aggregate: use mean flux values
        gene_features = np.mean(gene_samples, axis=0)

        # Assign experimental label
        if gene_str in essential_genes:
            label = 0  # essential
        elif gene_str in nonessential_genes:
            label = 1  # non-essential
        else:
            continue  # skip genes without experimental labels

        X_aggregated.append(gene_features)
        y_labels.append(label)
        valid_genes.append(gene_str)

    X = np.array(X_aggregated)
    y = np.array(y_labels)

    print(f"Final dataset: {X.shape[0]} genes, {X.shape[1]} features")
    print(f"Label distribution: {Counter(y)}")

    return X, y, valid_genes


def evaluate_model(y_true, y_pred, y_prob=None, model_name="Model"):
    """Evaluate model performance."""
    results = {
        'model': model_name,
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }

    if y_prob is not None:
        try:
            results['auc'] = roc_auc_score(y_true, y_prob)
        except:
            results['auc'] = None

    return results


# ============== Traditional ML Models ==============

def train_random_forest(X_train, y_train, X_test, y_test):
    """Train Random Forest classifier."""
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

    return model, y_pred, y_prob


def train_svm(X_train, y_train, X_test, y_test):
    """Train SVM classifier."""
    model = SVC(
        kernel='rbf',
        C=1.0,
        gamma='scale',
        probability=True,
        random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return model, y_pred, y_prob


def train_xgboost(X_train, y_train, X_test, y_test):
    """Train XGBoost classifier."""
    if not XGBOOST_AVAILABLE:
        return None, None, None

    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return model, y_pred, y_prob


# ============== Deep Learning Models ==============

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
        # x shape: (batch, features) -> (batch, 1, features)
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


class LSTMClassifier(nn.Module):
    """LSTM for flux feature classification."""

    def __init__(self, input_dim, hidden_dim=64, num_layers=2, num_classes=2):
        super(LSTMClassifier, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Reshape input into sequence
        self.seq_len = 32
        self.input_size = input_dim // self.seq_len + 1

        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3,
            bidirectional=True
        )

        self.fc = nn.Linear(hidden_dim * 2, num_classes)  # *2 for bidirectional

    def forward(self, x):
        batch_size = x.size(0)

        # Pad and reshape: (batch, features) -> (batch, seq_len, input_size)
        padded_size = self.seq_len * self.input_size
        if x.size(1) < padded_size:
            padding = torch.zeros(batch_size, padded_size - x.size(1), device=x.device)
            x = torch.cat([x, padding], dim=1)
        x = x[:, :padded_size].view(batch_size, self.seq_len, self.input_size)

        # LSTM forward
        lstm_out, _ = self.lstm(x)

        # Use last output
        out = self.fc(lstm_out[:, -1, :])

        return out


def train_deep_model(model, X_train, y_train, X_test, y_test,
                     epochs=100, batch_size=16, lr=0.001, device='cpu'):
    """Train a PyTorch model."""
    model = model.to(device)

    # Prepare data
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.LongTensor(y_train).to(device)
    X_test_t = torch.FloatTensor(X_test).to(device)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    # Training loop
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step(total_loss)

    # Evaluation
    model.eval()
    with torch.no_grad():
        outputs = model(X_test_t)
        probs = torch.softmax(outputs, dim=1)
        y_pred = outputs.argmax(dim=1).cpu().numpy()
        y_prob = probs[:, 1].cpu().numpy()

    return model, y_pred, y_prob


def train_cnn(X_train, y_train, X_test, y_test, device='cpu'):
    """Train CNN classifier."""
    if not TORCH_AVAILABLE:
        return None, None, None

    model = CNNClassifier(input_dim=X_train.shape[1])
    return train_deep_model(model, X_train, y_train, X_test, y_test, device=device)


def train_lstm(X_train, y_train, X_test, y_test, device='cpu'):
    """Train LSTM classifier."""
    if not TORCH_AVAILABLE:
        return None, None, None

    model = LSTMClassifier(input_dim=X_train.shape[1])
    return train_deep_model(model, X_train, y_train, X_test, y_test, device=device)


# ============== Main Training Pipeline ==============

def run_cross_validation(X, y, gene_ids=None, n_splits=5, random_state=42):
    """
    Run stratified k-fold cross-validation for all models.

    Returns:
        Tuple of (results_df, predictions_df) where predictions_df has per-gene predictions
    """
    device = 'cuda' if TORCH_AVAILABLE and torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scaler = StandardScaler()

    all_results = []
    all_predictions = []

    models_to_train = {
        'RandomForest': train_random_forest,
        'SVM': train_svm,
    }

    if XGBOOST_AVAILABLE:
        models_to_train['XGBoost'] = train_xgboost

    if TORCH_AVAILABLE:
        models_to_train['CNN'] = lambda Xtr, ytr, Xte, yte: train_cnn(Xtr, ytr, Xte, yte, device)
        models_to_train['LSTM'] = lambda Xtr, ytr, Xte, yte: train_lstm(Xtr, ytr, Xte, yte, device)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        print(f"\n{'='*50}")
        print(f"Fold {fold + 1}/{n_splits}")
        print(f"{'='*50}")

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Scale features
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        print(f"Train: {len(y_train)} samples, Test: {len(y_test)} samples")
        print(f"Train labels: {Counter(y_train)}, Test labels: {Counter(y_test)}")

        for model_name, train_func in models_to_train.items():
            print(f"\nTraining {model_name}...")

            try:
                model, y_pred, y_prob = train_func(
                    X_train_scaled, y_train, X_test_scaled, y_test
                )

                if y_pred is None:
                    continue

                results = evaluate_model(y_test, y_pred, y_prob, model_name)
                results['fold'] = fold + 1
                all_results.append(results)

                # Collect per-gene predictions for stacking
                if gene_ids is not None:
                    test_genes = [gene_ids[i] for i in test_idx]
                    for g, yt, yp, prob in zip(test_genes, y_test, y_pred, y_prob if y_prob is not None else [0.5]*len(y_test)):
                        all_predictions.append({
                            'fold': fold + 1,
                            'gene_id': g,
                            'true_label': int(yt),
                            'prediction': int(yp),
                            'probability': float(prob),
                            'method': model_name,
                        })

                print(f"  Accuracy: {results['accuracy']:.4f}, F1: {results['f1']:.4f}")

            except Exception as e:
                print(f"  Error: {e}")
                continue

    pred_df = pd.DataFrame(all_predictions) if all_predictions else pd.DataFrame()
    return pd.DataFrame(all_results), pred_df


def print_summary(results_df):
    """Print summary of cross-validation results."""
    print("\n" + "="*70)
    print("CROSS-VALIDATION RESULTS SUMMARY")
    print("="*70)

    summary = results_df.groupby('model').agg({
        'accuracy': ['mean', 'std'],
        'precision': ['mean', 'std'],
        'recall': ['mean', 'std'],
        'f1': ['mean', 'std'],
        'auc': ['mean', 'std']
    }).round(4)

    # Flatten column names
    summary.columns = ['_'.join(col).strip() for col in summary.columns.values]

    print("\nMean ± Std across folds:")
    print("-"*70)

    for model in summary.index:
        print(f"\n{model}:")
        print(f"  Accuracy:  {summary.loc[model, 'accuracy_mean']:.4f} ± {summary.loc[model, 'accuracy_std']:.4f}")
        print(f"  Precision: {summary.loc[model, 'precision_mean']:.4f} ± {summary.loc[model, 'precision_std']:.4f}")
        print(f"  Recall:    {summary.loc[model, 'recall_mean']:.4f} ± {summary.loc[model, 'recall_std']:.4f}")
        print(f"  F1 Score:  {summary.loc[model, 'f1_mean']:.4f} ± {summary.loc[model, 'f1_std']:.4f}")
        if pd.notna(summary.loc[model, 'auc_mean']):
            print(f"  AUC:       {summary.loc[model, 'auc_mean']:.4f} ± {summary.loc[model, 'auc_std']:.4f}")

    # Best model by F1
    best_model = summary['f1_mean'].idxmax()
    print(f"\n{'='*70}")
    print(f"Best model by F1 score: {best_model} ({summary.loc[best_model, 'f1_mean']:.4f})")
    print("="*70)

    return summary


def main():
    """Main training pipeline."""
    import argparse

    parser = argparse.ArgumentParser(description='Train models for Synechocystis gene essentiality prediction')
    parser.add_argument('--data_dir', type=str,
                       default='./data/synechocystis',
                       help='Directory containing flux sampling data')
    parser.add_argument('--essential_file', type=str,
                       default='./Synechocystis sp/essential_genes.txt',
                       help='File with essential gene IDs')
    parser.add_argument('--nonessential_file', type=str,
                       default='./Synechocystis sp/non_essential_genes.txt',
                       help='File with non-essential gene IDs')
    parser.add_argument('--n_folds', type=int, default=5,
                       help='Number of cross-validation folds')
    parser.add_argument('--output', type=str, default='./results',
                       help='Output directory for results')

    args = parser.parse_args()

    print("="*70)
    print("Synechocystis Gene Essentiality Prediction")
    print("="*70)

    # Load data
    print("\nLoading data...")
    X, y, gene_ids = load_data_with_experimental_labels(
        args.data_dir,
        args.essential_file,
        args.nonessential_file
    )

    # Run cross-validation
    print("\nRunning cross-validation...")
    results_df, pred_df = run_cross_validation(X, y, gene_ids=gene_ids, n_splits=args.n_folds)

    # Print summary
    summary = print_summary(results_df)

    # Save results
    import os
    os.makedirs(args.output, exist_ok=True)

    results_df.to_csv(f"{args.output}/cv_results.csv", index=False)
    summary.to_csv(f"{args.output}/summary.csv")
    if not pred_df.empty:
        pred_df.to_csv(f"{args.output}/ml_predictions.csv", index=False)
        print(f"Per-gene predictions saved to {args.output}/ml_predictions.csv")

    print(f"\nResults saved to {args.output}/")


if __name__ == '__main__':
    main()
