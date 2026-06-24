"""
Run FBA predictions for Synechocystis gene essentiality.

Based on paper (Joshi et al., 2017) Section 2.10:
- Autotrophic growth: CO2 uptake = 3.7 mmol/gDW/h
- All other carbon sources set to 0
- Light uptake: unconstrained (model finds minimum required)
"""

import sys
import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Add script directory to path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(SCRIPT_DIR, 'script'))
from ECMpy_function import get_enzyme_constraint_model


def setup_autotrophic_conditions(model):
    """
    Set up autotrophic growth conditions according to paper.

    From paper Section 2.10:
    - CO2 uptake: 3.7 mmol/gDW/h
    - All other carbon sources: 0
    - Light: unconstrained (minimum calculated by dual maximization)
    """
    print("\nSetting up autotrophic growth conditions...")

    # Find and set biomass objective
    biomass_rxns = ['BIOMASS_Ec_SynAuto', 'BIOMASS_Ec_SynAuto_1',
                    'BIOMASS_Ec_SynMixo_1', 'BIOMASS_Ec_SynHetero_1']

    for biomass_id in biomass_rxns:
        matching = [r for r in model.reactions if biomass_id in r.id]
        if matching:
            model.objective = matching[0].id
            print(f"Set objective to {matching[0].id}")
            break

    # Set exchange reactions
    for rxn in model.exchanges:
        rxn_id_lower = rxn.id.lower()

        # CO2 uptake: 3.7 mmol/gDW/h (from paper)
        if 'co2' in rxn_id_lower:
            rxn.lower_bound = -3.7  # Negative = uptake
            print(f"Set {rxn.id} lower_bound = -3.7 (CO2 uptake)")

        # Light uptake: allow uptake (unconstrained)
        elif 'photon' in rxn_id_lower or 'light' in rxn_id_lower:
            rxn.lower_bound = -1000  # Allow light uptake
            print(f"Set {rxn.id} lower_bound = -1000 (light uptake)")

        # Block glucose and other carbon sources
        elif 'glc' in rxn_id_lower or 'glucose' in rxn_id_lower:
            rxn.lower_bound = 0  # No glucose uptake
            print(f"Set {rxn.id} lower_bound = 0 (blocked for autotrophic)")

    return model


def run_fba_predictions(model_path, essential_genes, nonessential_genes,
                       biomass_threshold=0.1, output_dir='./Synechocystis sp',
                       method_name='ecFBA', output_prefix='ecfba'):
    """
    Run FBA-based gene essentiality predictions.

    Args:
        model_path: Path to metabolic model
        essential_genes: Set of essential gene IDs
        nonessential_genes: Set of non-essential gene IDs
        biomass_threshold: Essentiality threshold (default 0.1 = 10% of WT)
        output_dir: Output directory
        method_name: Label to write into exported metrics/results
        output_prefix: File prefix for exported predictions/metrics CSVs

    Returns:
        DataFrame with predictions and metrics dict
    """
    print("\n" + "="*70)
    print(f"Running {method_name} Predictions for Synechocystis")
    print("="*70)

    # Load model
    print(f"\nLoading model from {model_path}")
    model = get_enzyme_constraint_model(model_path)
    print("Loaded model with get_enzyme_constraint_model (enzyme-constrained workflow)")

    # Set up autotrophic growth conditions
    model = setup_autotrophic_conditions(model)

    # Get wild-type biomass
    print("\nOptimizing wild-type model...")
    wt_solution = model.optimize()
    wt_biomass = wt_solution.objective_value
    print(f"Wild-type biomass: {wt_biomass:.6f}")
    print(f"Essentiality threshold: relative_biomass < {biomass_threshold}")

    if wt_biomass <= 0:
        print("\nERROR: Wild-type biomass is 0 or negative!")
        print("Possible issues:")
        print("  1. Biomass reaction not found or incorrectly set")
        print("  2. Growth conditions not properly configured")
        print("  3. Model constraints too restrictive")
        return None, None

    # Run gene knockouts
    all_genes = essential_genes.union(nonessential_genes)
    print(f"\nTesting {len(all_genes)} gene knockouts...")
    print(f"  Essential: {len(essential_genes)}")
    print(f"  Non-essential: {len(nonessential_genes)}")

    results = []

    for i, gene_id in enumerate(sorted(all_genes), 1):
        if i % 20 == 0:
            print(f"  Progress: {i}/{len(all_genes)} genes tested")

        try:
            # Create model copy and knockout gene
            model_copy = model.copy()

            if gene_id not in [g.id for g in model_copy.genes]:
                print(f"  Warning: Gene {gene_id} not found in model")
                continue

            gene = model_copy.genes.get_by_id(gene_id)
            gene.knock_out()

            # Optimize
            solution = model_copy.optimize()

            if solution.status == 'optimal':
                ko_biomass = solution.objective_value
                relative_biomass = ko_biomass / wt_biomass
            else:
                ko_biomass = 0.0
                relative_biomass = 0.0

            # Predict essentiality
            prediction = 0 if relative_biomass < biomass_threshold else 1

            # True label
            true_label = 0 if gene_id in essential_genes else 1

            results.append({
                'gene_id': gene_id,
                'true_label': true_label,
                'true_label_str': 'Essential' if true_label == 0 else 'Non-essential',
                'prediction': prediction,
                'prediction_str': 'Essential' if prediction == 0 else 'Non-essential',
                'wt_biomass': wt_biomass,
                'ko_biomass': ko_biomass,
                'relative_biomass': relative_biomass,
                'biomass_threshold': biomass_threshold,
                'method': method_name,
                'model_path': model_path,
                'correct': true_label == prediction
            })

        except Exception as e:
            print(f"  Error processing {gene_id}: {e}")
            continue

    if not results:
        print(f"\nNo {method_name} predictions generated.")
        return None, None

    df = pd.DataFrame(results)

    # Backward-compatible columns for existing FBA outputs
    df['fba_prediction'] = df['prediction']
    df['fba_prediction_str'] = df['prediction_str']

    # Calculate metrics
    y_true = df['true_label'].values
    y_pred = df['prediction'].values

    metrics = {
        'method': method_name,
        'model_path': model_path,
        'biomass_threshold': biomass_threshold,
        'total_genes_tested': len(df),
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0)
    }

    # Print results
    print("\n" + "="*70)
    print(f"{method_name} Prediction Results")
    print("="*70)
    print(f"\nTotal predictions: {len(df)}")
    print(f"Correct predictions: {df['correct'].sum()} ({df['correct'].sum()/len(df)*100:.1f}%)")
    print(f"\nPerformance Metrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"                    Predicted Essential  Predicted Non-Essential")
    print(f"True Essential            {cm[0][0]:6d}              {cm[0][1]:6d}")
    print(f"True Non-Essential        {cm[1][0]:6d}              {cm[1][1]:6d}")

    # Save predictions
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f'{output_prefix}_predictions.csv')
    df.to_csv(output_file, index=False)
    print(f"\nPredictions saved to {output_file}")

    # Save metrics
    metrics_file = os.path.join(output_dir, f'{output_prefix}_metrics.csv')
    pd.DataFrame([metrics]).to_csv(metrics_file, index=False)
    print(f"Metrics saved to {metrics_file}")

    return df, metrics


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='Run FBA predictions for Synechocystis gene essentiality'
    )
    parser.add_argument('--model_path', type=str,
                       default='./Synechocystis sp/ecGEM_irr_enz_constraint.json',
                       help='Path to metabolic model')
    parser.add_argument('--essential_file', type=str,
                       default='./Synechocystis sp/essential_genes.txt',
                       help='File with essential gene IDs')
    parser.add_argument('--nonessential_file', type=str,
                       default='./Synechocystis sp/non_essential_genes.txt',
                       help='File with non-essential gene IDs')
    parser.add_argument('--output_dir', type=str,
                       default='./Synechocystis sp',
                       help='Output directory')
    parser.add_argument('--biomass_threshold', type=float, default=0.1,
                       help='Biomass threshold for essentiality (default: 0.1)')
    parser.add_argument('--output_prefix', type=str, default='ecfba',
                       help='File prefix for exported predictions/metrics (default: ecfba)')
    parser.add_argument('--method_name', type=str, default='ecFBA',
                       help='Method name recorded in exported metrics/results (default: ecFBA)')

    args = parser.parse_args()

    # Load gene labels
    with open(args.essential_file, 'r') as f:
        essential_genes = set(line.strip() for line in f if line.strip())
    with open(args.nonessential_file, 'r') as f:
        nonessential_genes = set(line.strip() for line in f if line.strip())

    print(f"Loaded gene labels:")
    print(f"  Essential: {len(essential_genes)}")
    print(f"  Non-essential: {len(nonessential_genes)}")

    # Run FBA predictions
    df, metrics = run_fba_predictions(
        args.model_path,
        essential_genes,
        nonessential_genes,
        biomass_threshold=args.biomass_threshold,
        output_dir=args.output_dir,
        method_name=args.method_name,
        output_prefix=args.output_prefix
    )

    if df is not None:
        print("\n" + "="*70)
        print("FBA predictions completed successfully!")
        print("="*70)
    else:
        print("\nFBA predictions failed. Please check the error messages above.")


if __name__ == '__main__':
    main()
