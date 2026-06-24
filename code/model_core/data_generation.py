"""
Flux sampling data generation with enzyme kinetics constraints for iML1515 model.

This script generates training data for gene deletion prediction by:
1. Loading enzyme-constrained metabolic model (ecGEM)
2. Performing gene knockouts
3. Sampling flux distributions using flux sampling
4. Generating feature vectors and labels

Data format matches deletionprediction-main:
- x: flux features (n_samples, n_reactions)
- y: essentiality labels (0=essential, 1=non-essential)
- z: gene/reaction names
"""

import sys
import os
import signal
import numpy as np
import pandas as pd
import cobra
import multiprocessing as mp
from multiprocessing import Process, Queue
import queue
from cobra.sampling import OptGPSampler, ACHRSampler
from typing import Dict, List, Tuple, Optional
import logging
import argparse
from tqdm import tqdm
import json
from datetime import datetime

# Add script directory to path
sys.path.append('./script/')
from ECMpy_function import get_enzyme_constraint_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SamplingFailed(RuntimeError):
    """Raised when flux sampling fails to converge for a deletion.

    Per Faure et al. 2023 / 2025NC FCL methodology, such deletions are
    dropped from the training/testing pool rather than backfilled with a
    repeated FBA solution.
    """


def _sampling_worker_spawn(model_path: str, no_enzyme_constraint: bool,
                           gene_id, n_samples: int, use_optgp: bool,
                           reaction_ids, result_q):
    """Run OptGP/ACHR in a fresh spawn-context process.

    Loads the model from disk, applies the same autotrophic medium
    overrides as the parent, knocks out gene_id (None = wild-type), then
    samples. Communicates result back via Queue.
    """
    try:
        import sys as _sys
        _sys.path.append('./script/')
        import numpy as _np
        import cobra as _cobra
        from cobra.sampling import OptGPSampler as _OptGP, ACHRSampler as _ACHR

        if no_enzyme_constraint:
            model = _cobra.io.load_json_model(model_path)
        else:
            from ECMpy_function import get_enzyme_constraint_model as _get_ec
            model = _get_ec(model_path)

        # Re-apply the same autotrophic medium as the parent (_setup_model)
        for biomass_id in ['BIOMASS_Ec_SynAuto_1', 'BIOMASS_Ec_SynMixo_1', 'BIOMASS_Ec_SynHetero_1']:
            if biomass_id in [r.id for r in model.reactions]:
                model.objective = biomass_id
                break
        for rxn in model.exchanges:
            rid = rxn.id.lower()
            if 'co2' in rid and 'reverse' not in rid:
                rxn.lower_bound = -3.7
            if 'photon' in rid and 'reverse' not in rid:
                rxn.lower_bound = -1000
            if 'glc' in rid and 'reverse' not in rid:
                rxn.lower_bound = 0

        if gene_id is not None:
            model.genes.get_by_id(gene_id).knock_out()

        if use_optgp:
            sampler = _OptGP(model, processes=1, thinning=10)
        else:
            sampler = _ACHR(model, thinning=10)
        samples = sampler.sample(n_samples)

        n_reactions = len(reaction_ids)
        flux_array = _np.zeros((n_samples, n_reactions))
        for i, rxn_id in enumerate(reaction_ids):
            if rxn_id in samples.columns:
                flux_array[:, i] = samples[rxn_id].values
        result_q.put(("success", flux_array))
    except Exception as e:
        import traceback
        result_q.put(("error", f"{e}\n{traceback.format_exc()}"))


class FluxSamplingDataGenerator:
    """Generate flux sampling data with enzyme kinetics constraints."""

    def __init__(self, model_path: str, n_samples: int = 100,
                 biomass_threshold: float = 0.1, thinning: int = 100,
                 use_optgp: bool = True, no_enzyme_constraint: bool = False,
                 sampling_timeout: int = 120):
        """
        Initialize data generator.

        Args:
            model_path: Path to enzyme-constrained model JSON file
            n_samples: Number of flux samples per knockout
            biomass_threshold: Minimum biomass for essentiality (fraction of WT)
            thinning: Thinning factor for ACHR sampler
            use_optgp: Use OptGPSampler (faster) instead of ACHRSampler
            no_enzyme_constraint: If True, load plain GEM without enzyme constraints
        """
        self.model_path = model_path
        self.n_samples = n_samples
        self.biomass_threshold = biomass_threshold
        self.thinning = thinning
        self.use_optgp = use_optgp
        self.sampling_timeout = sampling_timeout
        self.no_enzyme_constraint = no_enzyme_constraint

        logger.info(f"Loading model from {model_path}")
        if no_enzyme_constraint:
            logger.info("Loading plain GEM (no enzyme constraint)")
            self.base_model = cobra.io.load_json_model(model_path)
        else:
            self.base_model = get_enzyme_constraint_model(model_path)

        # Set objective function and growth conditions for Synechocystis
        self._setup_growth_conditions()

        # Get wild-type biomass
        self.wt_biomass = self._get_wildtype_biomass()
        logger.info(f"Wild-type biomass: {self.wt_biomass:.4f}")

        # Store reaction IDs for feature ordering
        self.reaction_ids = [rxn.id for rxn in self.base_model.reactions]
        self.n_reactions = len(self.reaction_ids)
        logger.info(f"Model has {self.n_reactions} reactions")

    def _setup_growth_conditions(self):
        """
        Set up objective function and growth conditions for the model.

        Based on the iSynCJ816 paper (Joshi et al., 2017):
        - Autotrophic growth conditions
        - CO2 uptake: 3.7 mmol/gDW/h
        - All other carbon sources set to 0
        - Light uptake: unconstrained (model will find minimum required)
        """
        model = self.base_model

        # Set autotrophic biomass as objective
        biomass_rxns = ['BIOMASS_Ec_SynAuto_1', 'BIOMASS_Ec_SynMixo_1', 'BIOMASS_Ec_SynHetero_1']
        for biomass_id in biomass_rxns:
            if biomass_id in [r.id for r in model.reactions]:
                model.objective = biomass_id
                logger.info(f"Set objective to {biomass_id}")
                break

        # Set up autotrophic growth conditions according to paper
        for rxn in model.exchanges:
            rxn_id_lower = rxn.id.lower()

            # CO2 uptake: 3.7 mmol/gDW/h (from paper Section 2.10)
            if 'co2' in rxn_id_lower and 'reverse' not in rxn_id_lower:
                rxn.lower_bound = -3.7  # Negative = uptake
                logger.info(f"Set {rxn.id} lower_bound = -3.7 (CO2 uptake, paper value)")

            # Light uptake: allow uptake (will be optimized)
            if 'photon' in rxn_id_lower and 'reverse' not in rxn_id_lower:
                rxn.lower_bound = -1000  # Allow light uptake
                logger.info(f"Set {rxn.id} lower_bound = -1000 (light uptake)")

            # Block glucose and other carbon sources for autotrophic growth
            if 'glc' in rxn_id_lower and 'reverse' not in rxn_id_lower:
                rxn.lower_bound = 0  # No glucose uptake
                logger.info(f"Set {rxn.id} lower_bound = 0 (blocked for autotrophic)")


    def _get_wildtype_biomass(self) -> float:
        """Get wild-type biomass production."""
        try:
            solution = self.base_model.optimize()
            if solution.status == 'optimal':
                return solution.objective_value
            else:
                logger.warning("Wild-type optimization not optimal, using default 0.5")
                return 0.5
        except Exception as e:
            logger.error(f"Error computing wild-type biomass: {e}")
            return 0.5

    def _knockout_gene(self, model: cobra.Model, gene_id: str) -> cobra.Model:
        """
        Perform gene knockout on model.

        Args:
            model: COBRApy model
            gene_id: Gene ID to knockout

        Returns:
            Model with gene knocked out
        """
        gene = model.genes.get_by_id(gene_id)
        gene.knock_out()
        return model

    def _is_essential(self, model: cobra.Model) -> bool:
        """
        Check if knockout is essential based on biomass production.

        Args:
            model: Knockout model

        Returns:
            True if essential (biomass < threshold), False otherwise
        """
        try:
            solution = model.optimize()
            if solution.status != 'optimal':
                return True  # Cannot grow = essential

            biomass = solution.objective_value
            relative_biomass = biomass / self.wt_biomass

            return relative_biomass < self.biomass_threshold

        except Exception as e:
            logger.debug(f"Optimization failed: {e}")
            return True  # Assume essential if optimization fails

    def _sample_fluxes(self, model: cobra.Model, timeout: int = None,
                       gene_id: Optional[str] = None) -> np.ndarray:
        """
        Sample flux distributions in-process.

        Aligned with Faure et al. 2023 / 2025NC FCL methodology:
        deletions where sampling fails are dropped (raise SamplingFailed),
        not backfilled with a repeated FBA solution.

        Note. We deliberately keep this in-process (no Process+Queue,
        no spawn). On this host the GLPK solver state interacts badly
        with multiprocessing — both fork (deadlock) and spawn (also
        deadlock through ECMpy re-init) cause the child to spin
        indefinitely. In-process direct calls reliably finish in ~27s.

        For genes that legitimately spin forever in-process (rare),
        the outer orchestrator handles wall-clock timeout by running
        each gene as its own OS-level Python subprocess.
        """
        try:
            if self.use_optgp:
                sampler = OptGPSampler(model, processes=1, thinning=10)
            else:
                sampler = ACHRSampler(model, thinning=10)
            samples = sampler.sample(self.n_samples)
        except Exception as e:
            raise SamplingFailed(f"Sampler raised: {e}") from e

        n_reactions = len(self.reaction_ids)
        flux_array = np.zeros((self.n_samples, n_reactions))
        for i, rxn_id in enumerate(self.reaction_ids):
            if rxn_id in samples.columns:
                flux_array[:, i] = samples[rxn_id].values

        unique_rows = len({tuple(r) for r in flux_array[: min(20, self.n_samples)]})
        if unique_rows == 1:
            raise SamplingFailed("Sampler returned degenerate samples (all rows identical)")

        return flux_array

    def generate_knockout_data(self, gene_ids: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate flux sampling data for multiple gene knockouts.

        Args:
            gene_ids: List of gene IDs to knockout

        Returns:
            Tuple of (X, y, z) where:
                X: flux features (n_total_samples, n_reactions)
                y: labels (n_total_samples,) - 0=essential, 1=non-essential
                z: gene names (n_total_samples,)
        """
        X_list = []
        y_list = []
        z_list = []

        logger.info(f"Generating data for {len(gene_ids)} gene knockouts")

        for gene_id in tqdm(gene_ids, desc="Processing knockouts"):
            try:
                # Create fresh model copy for each knockout
                model = self.base_model.copy()

                # Perform knockout
                model = self._knockout_gene(model, gene_id)

                # Check essentiality
                is_essential = self._is_essential(model)
                label = 0 if is_essential else 1  # 0=essential, 1=non-essential

                # Sample fluxes
                try:
                    flux_samples = self._sample_fluxes(model, gene_id=gene_id)
                except SamplingFailed as sf:
                    logger.warning(f"Gene {gene_id}: sampling failed ({sf}); dropping per FCL methodology")
                    continue

                # Store data
                X_list.append(flux_samples)
                y_list.extend([label] * self.n_samples)
                z_list.extend([gene_id] * self.n_samples)

                logger.debug(f"Gene {gene_id}: {'essential' if is_essential else 'non-essential'}, "
                           f"{flux_samples.shape[0]} samples")

            except Exception as e:
                logger.error(f"Error processing gene {gene_id}: {e}")
                continue

        # Concatenate all data
        X = np.vstack(X_list)
        y = np.array(y_list)
        z = np.array(z_list)

        logger.info(f"Generated data shape: X={X.shape}, y={y.shape}, z={z.shape}")
        logger.info(f"Essential genes: {np.sum(y==0)}, Non-essential: {np.sum(y==1)}")

        return X, y, z

    def save_data(self, X: np.ndarray, y: np.ndarray, z: np.ndarray,
                  output_path: str, prefix: str = "iml1515"):
        """
        Save data in NPZ format (compatible with deletionprediction-main).

        Args:
            X: flux features
            y: labels
            z: gene names
            output_path: directory to save data
            prefix: filename prefix
        """
        os.makedirs(output_path, exist_ok=True)

        # Split into essential and non-essential
        essential_mask = (y == 0)
        nonessential_mask = (y == 1)

        # Save essential data
        essential_file = os.path.join(output_path, f"{prefix}_1x_essential.npz")
        np.savez_compressed(
            essential_file,
            x=X[essential_mask],
            y=y[essential_mask],
            z=z[essential_mask]
        )
        logger.info(f"Saved essential data to {essential_file}")

        # Save non-essential data
        nonessential_file = os.path.join(output_path, f"{prefix}_1x_nonessential.npz")
        np.savez_compressed(
            nonessential_file,
            x=X[nonessential_mask],
            y=y[nonessential_mask],
            z=z[nonessential_mask]
        )
        logger.info(f"Saved non-essential data to {nonessential_file}")

        # Save metadata
        metadata = {
            'n_reactions': self.n_reactions,
            'n_samples_per_knockout': self.n_samples,
            'biomass_threshold': self.biomass_threshold,
            'wt_biomass': self.wt_biomass,
            'reaction_ids': self.reaction_ids
        }
        metadata_file = os.path.join(output_path, f"{prefix}_metadata.npz")
        np.savez(metadata_file, **metadata)
        logger.info(f"Saved metadata to {metadata_file}")

    def generate_knockout_data_incremental(self, gene_ids: List[str],
                                           output_path: str,
                                           prefix: str = "iml1515",
                                           save_every: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate flux sampling data with incremental saving and checkpoint support.

        This method saves data after processing each gene (or every N genes),
        allowing recovery from interruptions.

        Args:
            gene_ids: List of gene IDs to knockout
            output_path: Directory to save checkpoint and final data
            prefix: Filename prefix
            save_every: Save checkpoint every N genes (default: 1)

        Returns:
            Tuple of (X, y, z) with all data
        """
        os.makedirs(output_path, exist_ok=True)

        # Checkpoint file paths
        checkpoint_dir = os.path.join(output_path, f"{prefix}_checkpoint")
        os.makedirs(checkpoint_dir, exist_ok=True)
        progress_file = os.path.join(checkpoint_dir, "progress.json")

        # Load existing progress if available
        completed_genes = set()
        X_list = []
        y_list = []
        z_list = []

        if os.path.exists(progress_file):
            with open(progress_file, 'r') as f:
                progress = json.load(f)
                completed_genes = set(progress.get('completed_genes', []))
            logger.info(f"Resuming from checkpoint: {len(completed_genes)} genes already completed")

            # Load existing data
            for gene_id in completed_genes:
                gene_file = os.path.join(checkpoint_dir, f"{gene_id}.npz")
                if os.path.exists(gene_file):
                    data = np.load(gene_file)
                    X_list.append(data['x'])
                    y_list.extend(data['y'].tolist())
                    z_list.extend(data['z'].tolist())

        # Filter out already completed genes
        remaining_genes = [g for g in gene_ids if g not in completed_genes]
        logger.info(f"Processing {len(remaining_genes)} remaining genes (out of {len(gene_ids)} total)")

        genes_since_save = 0

        for gene_id in tqdm(remaining_genes, desc="Processing knockouts"):
            try:
                # Create fresh model copy for each knockout
                model = self.base_model.copy()

                # Perform knockout
                model = self._knockout_gene(model, gene_id)

                # Check essentiality
                is_essential = self._is_essential(model)
                label = 0 if is_essential else 1  # 0=essential, 1=non-essential

                # Sample fluxes
                try:
                    flux_samples = self._sample_fluxes(model, gene_id=gene_id)
                except SamplingFailed as sf:
                    logger.warning(f"Gene {gene_id}: sampling failed ({sf}); dropping per FCL methodology")
                    failed_file = os.path.join(checkpoint_dir, "failed_genes.txt")
                    with open(failed_file, 'a') as fh:
                        fh.write(f"{gene_id}\t{sf}\n")
                    continue

                # Save individual gene data immediately
                gene_file = os.path.join(checkpoint_dir, f"{gene_id}.npz")
                gene_y = np.array([label] * self.n_samples)
                gene_z = np.array([gene_id] * self.n_samples)
                np.savez_compressed(gene_file, x=flux_samples, y=gene_y, z=gene_z)

                # Store in memory
                X_list.append(flux_samples)
                y_list.extend([label] * self.n_samples)
                z_list.extend([gene_id] * self.n_samples)

                # Update completed genes
                completed_genes.add(gene_id)
                genes_since_save += 1

                # Save progress checkpoint
                if genes_since_save >= save_every:
                    self._save_progress(progress_file, completed_genes, gene_ids)
                    genes_since_save = 0
                    logger.debug(f"Checkpoint saved: {len(completed_genes)}/{len(gene_ids)} genes completed")

                logger.debug(f"Gene {gene_id}: {'essential' if is_essential else 'non-essential'}, "
                           f"{flux_samples.shape[0]} samples")

            except Exception as e:
                logger.error(f"Error processing gene {gene_id}: {e}")
                continue

        # Final progress save
        self._save_progress(progress_file, completed_genes, gene_ids)

        # Concatenate all data
        if X_list:
            X = np.vstack(X_list)
            y = np.array(y_list)
            z = np.array(z_list)
        else:
            X = np.zeros((0, self.n_reactions))
            y = np.array([])
            z = np.array([])

        logger.info(f"Generated data shape: X={X.shape}, y={y.shape}, z={z.shape}")
        logger.info(f"Essential genes: {np.sum(y==0)}, Non-essential: {np.sum(y==1)}")

        return X, y, z

    def _save_progress(self, progress_file: str, completed_genes: set, all_genes: List[str]):
        """Save progress to checkpoint file."""
        progress = {
            'completed_genes': list(completed_genes),
            'total_genes': len(all_genes),
            'last_updated': datetime.now().isoformat()
        }
        with open(progress_file, 'w') as f:
            json.dump(progress, f, indent=2)

    def merge_checkpoint_to_final(self, output_path: str, prefix: str = "iml1515",
                                   cleanup: bool = False):
        """
        Merge checkpoint data into final NPZ files.

        Args:
            output_path: Directory containing checkpoint data
            prefix: Filename prefix
            cleanup: If True, delete checkpoint files after merging
        """
        checkpoint_dir = os.path.join(output_path, f"{prefix}_checkpoint")

        if not os.path.exists(checkpoint_dir):
            logger.warning(f"No checkpoint directory found at {checkpoint_dir}")
            return

        X_list = []
        y_list = []
        z_list = []

        # Load all gene data files
        gene_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.npz')]
        logger.info(f"Merging {len(gene_files)} gene files from checkpoint")

        for gene_file in tqdm(gene_files, desc="Merging checkpoint files"):
            file_path = os.path.join(checkpoint_dir, gene_file)
            data = np.load(file_path)
            X_list.append(data['x'])
            y_list.extend(data['y'].tolist())
            z_list.extend(data['z'].tolist())

        if X_list:
            X = np.vstack(X_list)
            y = np.array(y_list)
            z = np.array(z_list)

            # Save final data
            self.save_data(X, y, z, output_path, prefix)

            if cleanup:
                import shutil
                shutil.rmtree(checkpoint_dir)
                logger.info(f"Cleaned up checkpoint directory: {checkpoint_dir}")
        else:
            logger.warning("No data found in checkpoint files")


def get_gene_list(model_path: str, gene_list_file: str = None) -> List[str]:
    """
    Get list of genes to knockout.

    Args:
        model_path: Path to model file
        gene_list_file: Optional file with gene IDs (one per line)

    Returns:
        List of gene IDs
    """
    if gene_list_file and os.path.exists(gene_list_file):
        logger.info(f"Loading gene list from {gene_list_file}")
        with open(gene_list_file, 'r') as f:
            genes = [line.strip() for line in f if line.strip()]
        return genes
    else:
        # Use all genes from model
        logger.info("Using all genes from model")
        model = get_enzyme_constraint_model(model_path)
        return [gene.id for gene in model.genes]


def main():
    parser = argparse.ArgumentParser(
        description='Generate flux sampling data with enzyme kinetics constraints'
    )
    parser.add_argument('--model', type=str, required=True,
                       help='Path to enzyme-constrained model JSON file')
    parser.add_argument('--output', type=str, default='./data',
                       help='Output directory for data files')
    parser.add_argument('--gene_list', type=str, default=None,
                       help='Optional file with gene IDs to knockout (one per line)')
    parser.add_argument('--n_samples', type=int, default=100,
                       help='Number of flux samples per knockout')
    parser.add_argument('--biomass_threshold', type=float, default=0.1,
                       help='Biomass threshold for essentiality (fraction of WT)')
    parser.add_argument('--thinning', type=int, default=100,
                       help='Thinning factor for sampler')
    parser.add_argument('--prefix', type=str, default='iml1515',
                       help='Prefix for output files')
    parser.add_argument('--use_optgp', type=bool, default=True,
                       help='Use OptGPSampler (faster) instead of ACHRSampler')
    parser.add_argument('--fast_mode', action='store_true',
                       help='Fast mode: use FBA instead of sampling (much faster)')
    parser.add_argument('--incremental', action='store_true',
                       help='Enable incremental saving with checkpoint support')
    parser.add_argument('--save_every', type=int, default=1,
                       help='Save checkpoint every N genes (only with --incremental)')
    parser.add_argument('--merge_checkpoint', action='store_true',
                       help='Merge existing checkpoint data into final files')
    parser.add_argument('--cleanup', action='store_true',
                       help='Delete checkpoint files after merging (use with --merge_checkpoint)')
    parser.add_argument('--wt_only', action='store_true',
                       help='Generate wild-type (no KO) flux sampling data only')
    parser.add_argument('--timeout', type=int, default=120,
                       help='Sampling timeout in seconds (used by WT-only mode and KO sampling fallback)')
    parser.add_argument('--no_enzyme_constraint', action='store_true',
                       help='Load plain GEM without enzyme constraints (ablation study)')

    args = parser.parse_args()

    # Get gene list
    gene_ids = get_gene_list(args.model, args.gene_list)
    logger.info(f"Processing {len(gene_ids)} genes")

    # Initialize generator
    if args.fast_mode:
        logger.info("Fast mode enabled: using FBA instead of sampling")
        args.n_samples = 1  # Only need 1 sample in fast mode

    generator = FluxSamplingDataGenerator(
        model_path=args.model,
        n_samples=args.n_samples,
        biomass_threshold=args.biomass_threshold,
        thinning=args.thinning,
        use_optgp=args.use_optgp,
        no_enzyme_constraint=args.no_enzyme_constraint,
        sampling_timeout=args.timeout
    )

    # Handle merge checkpoint mode
    if args.merge_checkpoint:
        logger.info("Merging checkpoint data into final files...")
        generator.merge_checkpoint_to_final(args.output, args.prefix, args.cleanup)
        logger.info("Merge complete!")
        return

    # Generate WT-only data (no KO)
    if args.wt_only:
        logger.info("WT-only mode: sampling wild-type fluxes")
        flux_samples = generator._sample_fluxes(generator.base_model, timeout=int(args.timeout))
        y = np.full((flux_samples.shape[0],), -1, dtype=int)  # placeholder
        z = np.array(["WT"] * flux_samples.shape[0], dtype=object)

        wt_file = os.path.join(args.output, f"{args.prefix}_1x_wt.npz")
        np.savez_compressed(wt_file, x=flux_samples, y=y, z=z)
        logger.info(f"Saved WT data to {wt_file}")
        return

    # Generate data
    if args.incremental:
        logger.info(f"Incremental mode enabled: saving every {args.save_every} gene(s)")
        X, y, z = generator.generate_knockout_data_incremental(
            gene_ids, args.output, args.prefix, args.save_every
        )
        # Save final merged data
        generator.save_data(X, y, z, args.output, args.prefix)
    else:
        X, y, z = generator.generate_knockout_data(gene_ids)
        generator.save_data(X, y, z, args.output, args.prefix)

    logger.info("Data generation complete!")


if __name__ == '__main__':
    main()
