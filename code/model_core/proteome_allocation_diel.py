"""Coarse-grained proteome allocation overlay for diel ecFBA.

Why this exists
---------------
Standard ecFBA couples enzyme amount and catalytic flux 1:1 via v/kcat_MW.
That coupling is the reason steady-state ecFBA cannot reproduce Low-Light
Essential (LLE) genes: an enzyme cannot hold unused capacity, so flux-cap
knockdown always yields ratio = f regardless of light.

This overlay introduces an explicit enzyme-mass variable E_antenna for the
light-harvesting sector. The cell may build more antenna protein than the
current photon flux demands (paying the protein budget). At low light, a
floor on E_antenna forces over-build → CRISPRi knockdown violates the floor
→ biomass crashes (LLE). At high light, the floor relaxes and dissipation
reactions (NPQ, extra ATPM) dump excess electrons → knockdown does little
(LINE / HLE).

Designed as a minimal-invasion overlay: it modifies the existing enzyme
pool constraint in place rather than rebuilding the model.

Usage
-----
    from diel_ecfba import DielConfig, DielModelBuilder
    from proteome_allocation_diel import (
        AllocationConfig, add_proteome_allocation_constraints,
        apply_crispri_kd, simulate_lle_test,
    )

    diel = DielModelBuilder(base_model, model_dict, DielConfig()).build()
    add_proteome_allocation_constraints(
        diel, kcat_mw=kcat_mw_dict,
        photon_day=30, photon_night=0,
        cfg=AllocationConfig(), is_diel=True,
    )
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cobra
import numpy as np


# ---------------------------------------------------------------------------
# Sector reaction lists — EDIT TO MATCH YOUR ecGEM
# ---------------------------------------------------------------------------
# These IDs were taken from iSynCJ816 / Synechocystis ecGEM. If your model
# uses different IDs (e.g. PSII_LL, PSII_HL, ANTENNA_PBS), update these
# lists. The base IDs given here will be matched in both Day and Night
# phases automatically.

ANTENNA_RXNS: List[str] = [
    # PSII reaction-center photochemistry
    "PSIIa", "PSIIb", "PSIIc",
    # PSI photochemistry
    "PSIa_num1", "PSIa_num2",
    "PSIb_num1", "PSIb_num2",
    "PSI_2a_num1", "PSI_2a_num2",
    # Cytochrome b6/f complex (electron transport between PSII and PSI;
    # phycobilisome-coupled in cyanobacteria — apcB controls these)
    "CBFCua", "CBFCub", "CBFCuc", "CBFCud", "CBFCue", "CBFCuf",
    "CBFCpa", "CBFCpb", "CBFCpc", "CBFCpd", "CBFCpe", "CBFCpf",
    "CBFC2ub", "CBFC2pb",
    # Ferredoxin-quinone reductase (cyclic electron flow around PSI)
    "FQRa", "FQRb",
    # Oxygen evolving complex (PSII donor side)
    "OECa", "OECb", "OECc", "OECd", "OECe",
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class AllocationConfig:
    """Proteome allocation parameters.

    All sector sizes are expressed as fractions of `total_proteome_ub`
    (= the existing enzyme_pool ub, typically 0.5 g_protein / gDW / h).

    Antenna floor profile (linear ramp on photon):
        photon <= ph_antenna_low   →   floor = phi_antenna_max
        photon >= ph_antenna_high  →   floor = phi_antenna_min
        in-between                 →   linear interpolation

    Tuning intuition:
        - phi_antenna_max controls how strongly LLE bites at low light.
          Larger = stronger LLE (but risk of WT infeasibility if too large).
        - phi_antenna_min should be roughly the antenna mass WT uses at
          saturating light, so that high-light WT is feasible without
          forcing over-allocation.
    """
    # Total proteome capacity (must match existing model's enzyme_pool ub)
    total_proteome_ub: float = 0.5

    # Antenna sector floor curve
    phi_antenna_max: float = 0.30
    phi_antenna_min: float = 0.05
    ph_antenna_low: float = 30.0
    ph_antenna_high: float = 200.0

    # Effective catalytic constant for antenna sector (auto-detected if None).
    # Used in v_antenna ≤ kcat_avg × E_antenna capacity coupling.
    kcat_antenna_avg: Optional[float] = None

    # Allow KD to violate the floor (soft floor)?
    # If True, the floor is a penalty term on the objective instead of a
    # hard constraint — useful when LP infeasibility breaks downstream tools.
    # Default False = hard floor, biomass goes to 0 when violated.
    soft_floor: bool = False
    soft_floor_penalty: float = 100.0   # objective penalty per unit violation

    # NPQ thermal dissipation (photon excited-state sink)
    add_npq: bool = True
    npq_metabolite_id: str = "photon_e1_u"
    npq_ub: float = 999999.0
    # Force absorbed photon flux equal to incident so NPQ is exercised
    force_photon_uptake: bool = True

    # High-light extra ATPM (D1 repair / ROS detox cost)
    add_high_light_atpm: bool = True
    atpm_rxn_id: str = "ATPM"
    atpm_high_light_threshold: float = 100.0
    atpm_high_light_slope: float = 0.05   # mmol/gDW/h per (photon - threshold)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _strip_phase(rxn_id: str) -> Tuple[str, str]:
    """Split a reaction id into (base, suffix) where suffix is _Day/_Night/''."""
    for s in ("_Day", "_Night"):
        if rxn_id.endswith(s):
            return rxn_id[: -len(s)], s
    return rxn_id, ""


def _resolve_sector_rxns(model: cobra.Model,
                         base_ids: List[str],
                         suffix: str = "") -> List[cobra.Reaction]:
    out = []
    for b in base_ids:
        full = b + suffix
        if model.reactions.has_id(full):
            out.append(model.reactions.get_by_id(full))
    return out


def antenna_floor_for_light(cfg: AllocationConfig, photon: float) -> float:
    """Antenna enzyme-mass floor (g_protein / gDW / h) at given photon flux."""
    if photon <= cfg.ph_antenna_low:
        phi = cfg.phi_antenna_max
    elif photon >= cfg.ph_antenna_high:
        phi = cfg.phi_antenna_min
    else:
        t = (photon - cfg.ph_antenna_low) / (cfg.ph_antenna_high - cfg.ph_antenna_low)
        phi = cfg.phi_antenna_max + t * (cfg.phi_antenna_min - cfg.phi_antenna_max)
    return phi * cfg.total_proteome_ub


def _find_pool_constraint(model: cobra.Model, suffix: str):
    """Locate the existing enzyme_pool constraint for this phase.

    The original diel_ecfba.py names them 'enzyme_pool_Day' / 'enzyme_pool_Night'.
    A flat (non-diel) ECMpy model has an unnamed UUID constraint, which we
    detect by its 0 < ub < 1e5 signature.
    """
    if suffix:
        wanted = f"enzyme_pool{suffix}"
        for c in model.constraints:
            if c.name == wanted:
                return c
    # Fallback: scan for the UUID-named pool constraint
    for c in model.constraints:
        if c.name.startswith(("M_", "C_")):
            continue
        if c.ub is not None and 0 < c.ub < 1e5 and (c.lb in (None, 0)):
            return c
    return None


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------

def add_proteome_allocation_constraints(
    model: cobra.Model,
    kcat_mw: Dict[str, float],
    photon_day: float,
    photon_night: float = 0.0,
    cfg: Optional[AllocationConfig] = None,
    is_diel: bool = True,
) -> Dict[str, object]:
    """Overlay coarse-grained proteome allocation on an existing ec(diel)FBA model.

    Returns a dict of all objects added (variables, constraints, reactions) so
    the caller can clean up if needed.

    Modifies the model in place:
      - Adds E_antenna_<phase> variable per phase.
      - Adds catalytic-capacity coupling: Σ v_antenna ≤ kcat_avg × E_antenna.
      - Adds floor constraint: E_antenna_Day ≥ floor(photon_day).
      - Repartitions the existing enzyme_pool constraint: removes antenna
        v_i/kcat_MW_i terms, adds E_antenna term (so antenna mass is still
        counted against the total budget).
      - (Optional) Adds NPQ thermal sink reaction and high-light ATPM lb.
      - (Optional) Forces EX_photon_e_reverse = incident light.
    """
    cfg = cfg or AllocationConfig()
    added: Dict[str, object] = {}

    # Auto-detect representative antenna kcat
    if cfg.kcat_antenna_avg is None:
        kcats = [kcat_mw[b] for b in ANTENNA_RXNS if b in kcat_mw and kcat_mw[b] > 0]
        cfg.kcat_antenna_avg = float(np.median(kcats)) if kcats else 1500.0

    phases = [("_Day", photon_day), ("_Night", photon_night)] if is_diel else [("", photon_day)]

    for suffix, photon in phases:
        ant_rxns = _resolve_sector_rxns(model, ANTENNA_RXNS, suffix)
        if not ant_rxns:
            continue

        # ── 1. Force photon uptake equal to incident (so NPQ is exercised) ──
        if cfg.force_photon_uptake and suffix != "_Night":
            phot_rxn_id = f"EX_photon_e_reverse{suffix}"
            if model.reactions.has_id(phot_rxn_id):
                phot = model.reactions.get_by_id(phot_rxn_id)
                phot.lower_bound = float(photon)
                phot.upper_bound = float(photon)
                # Close the export escape route so excess photons cannot leak
                exp_id = f"EX_photon_e{suffix}"
                if model.reactions.has_id(exp_id):
                    model.reactions.get_by_id(exp_id).upper_bound = 0.0
                rev_id = f"PHOtex_1_reverse{suffix}"
                if model.reactions.has_id(rev_id):
                    model.reactions.get_by_id(rev_id).upper_bound = 0.0

        # ── 2. Explicit antenna mass variable ──
        e_var = model.problem.Variable(
            f"E_antenna{suffix}",
            lb=0.0,
            ub=cfg.phi_antenna_max * cfg.total_proteome_ub,
        )
        model.add_cons_vars([e_var])
        added[f"E_antenna{suffix}"] = e_var

        # ── 3. Catalytic-capacity coupling: Σ v_antenna - kcat × E ≤ 0 ──
        cap_expr = (sum(r.forward_variable for r in ant_rxns)
                    - cfg.kcat_antenna_avg * e_var)
        cap_cons = model.problem.Constraint(
            cap_expr, ub=0, name=f"antenna_capacity{suffix}",
        )
        model.add_cons_vars([cap_cons])
        added[f"antenna_capacity{suffix}"] = cap_cons

        # ── 4. Antenna floor: E_antenna ≥ floor(photon) ──
        floor = (cfg.phi_antenna_min * cfg.total_proteome_ub if suffix == "_Night"
                 else antenna_floor_for_light(cfg, photon))
        floor_cons = model.problem.Constraint(
            e_var, lb=floor, name=f"antenna_floor{suffix}",
        )
        model.add_cons_vars([floor_cons])
        added[f"antenna_floor{suffix}"] = (floor_cons, floor)

        # ── 5. Repartition the enzyme pool constraint ──
        # Original:  Σ_all (v_i / kcat_MW_i) ≤ 0.5
        # New form:  Σ_non_antenna (v_i / kcat_MW_i) + 1.0 × E_antenna ≤ 0.5
        # i.e. antenna's old v/kcat_MW coefficient is zeroed and E_antenna
        # gets a coefficient of 1.0 (its own units are g_protein / gDW / h).
        pool = _find_pool_constraint(model, suffix)
        if pool is not None:
            update = {}
            for r in ant_rxns:
                base, _ = _strip_phase(r.id)
                kw = kcat_mw.get(base)
                if kw and kw > 0:
                    update[r.forward_variable] = 0.0
            update[e_var] = 1.0
            pool.set_linear_coefficients(update)

        # ── 6. NPQ thermal dissipation (day only) ──
        if cfg.add_npq and suffix != "_Night":
            met_id = cfg.npq_metabolite_id + (suffix if is_diel else "")
            if not model.metabolites.has_id(met_id):
                met_id = cfg.npq_metabolite_id   # fall back to base id
            if model.metabolites.has_id(met_id):
                npq = cobra.Reaction(f"NPQ_thermal{suffix}")
                npq.lower_bound = 0
                npq.upper_bound = cfg.npq_ub
                npq.add_metabolites({model.metabolites.get_by_id(met_id): -1.0})
                model.add_reactions([npq])
                added[f"NPQ_thermal{suffix}"] = npq

        # ── 7. High-light extra ATPM ──
        if cfg.add_high_light_atpm and suffix != "_Night":
            atpm_id = cfg.atpm_rxn_id + suffix
            if model.reactions.has_id(atpm_id):
                extra = (max(0.0, photon - cfg.atpm_high_light_threshold)
                         * cfg.atpm_high_light_slope)
                if extra > 0:
                    atpm = model.reactions.get_by_id(atpm_id)
                    atpm.lower_bound = max(atpm.lower_bound, extra)
                    added[f"atpm_lb{suffix}"] = extra

    model.solver.update()
    # Set a per-LP timeout so degenerate KD instances cannot hang the solver
    try:
        model.solver.configuration.timeout = 10
    except Exception:
        pass
    return added


# ---------------------------------------------------------------------------
# CRISPRi knockdown — caps the enzyme MASS contribution, not the flux directly
# ---------------------------------------------------------------------------

def compute_native_enzyme_mass(
    model: cobra.Model,
    gene_id: str,
    kcat_mw: Dict[str, float],
    wt_fluxes: Optional[Dict[str, float]] = None,
) -> float:
    """E_native(gene) = Σ_{rxns of gene} (|v_WT| / kcat_MW) summed across phases.

    If wt_fluxes is None, solves the model first.
    """
    if wt_fluxes is None:
        sol = model.optimize()
        if sol.status != "optimal":
            return 0.0
        wt_fluxes = sol.fluxes.to_dict()

    if gene_id not in [g.id for g in model.genes]:
        return 0.0

    total = 0.0
    for r in model.reactions:
        if not any(g.id == gene_id for g in r.genes):
            continue
        base, _ = _strip_phase(r.id)
        kw = kcat_mw.get(base)
        if kw is None or kw <= 0:
            continue
        v = abs(float(wt_fluxes.get(r.id, 0.0)))
        total += v / kw
    return total


def apply_crispri_kd(
    model: cobra.Model,
    gene_id: str,
    fraction: float,
    kcat_mw: Dict[str, float],
    e_native: Optional[float] = None,
    wt_fluxes: Optional[Dict[str, float]] = None,
    use_antenna_var: bool = True,
):
    """Cap a gene's enzyme activity at `fraction × native`.

    Hybrid cap strategy:
      - For reactions with known kcat_MW: cap Σ(v/kcat_MW) ≤ f × E_native
        (proper enzyme-mass cap, matches proteome budget semantics).
      - For reactions WITHOUT kcat_MW (e.g. ATP synthase in this ecGEM):
        fall back to flux-cap   v_rxn ≤ f × |v_WT|.
      - For antenna genes: also cap E_antenna_<phase> so the floor
        constraint becomes binding (the LLE-generating mechanism).
    """
    rxns = [r for r in model.reactions if any(g.id == gene_id for g in r.genes)]
    if not rxns or fraction >= 1.0:
        return []

    if wt_fluxes is None:
        sol = model.optimize()
        if sol.status != "optimal":
            return []
        wt_fluxes = sol.fluxes.to_dict()

    if e_native is None:
        e_native = compute_native_enzyme_mass(model, gene_id, kcat_mw, wt_fluxes)

    added = []
    has_antenna = False
    enzyme_mass_terms = []

    # Use a tiny epsilon for fraction=0 to avoid GLPK degenerate-LP hangs.
    # Setting r.upper_bound = 0 exactly is mathematically a full KO but
    # often pushes simplex into long anti-cycling sequences. 1e-6 is small
    # enough that biomass is still ~0 but the LP solves quickly.
    f_eff = max(fraction, 1e-6)

    # Split reactions into "has kcat_MW" (enzyme-mass cap) vs "no kcat_MW"
    # (flux cap). Flux caps are applied directly to each reaction's ub.
    for r in rxns:
        base, _ = _strip_phase(r.id)
        kw = kcat_mw.get(base)
        v_wt = abs(float(wt_fluxes.get(r.id, 0.0)))
        if base in ANTENNA_RXNS:
            has_antenna = True
        if kw and kw > 0:
            enzyme_mass_terms.append(r.forward_variable * (1.0 / kw))
        else:
            # Fallback: flux-cap. r.upper_bound assignment is auto-restored
            # by `with model:` context.
            if v_wt > 1e-9:
                r.upper_bound = f_eff * v_wt

    # 1. Enzyme-mass cap for the reactions with kcat_MW
    if enzyme_mass_terms and e_native > 1e-12:
        c1 = model.problem.Constraint(
            sum(enzyme_mass_terms), lb=0, ub=f_eff * e_native,
            name=f"kd_emass_{gene_id}",
        )
        model.add_cons_vars([c1])
        added.append(c1)

    # 2. Antenna-mass variable cap (the LLE-generating step)
    if use_antenna_var and has_antenna:
        for suffix in ("_Day", "_Night", ""):
            var_name = f"E_antenna{suffix}"
            try:
                e_var = model.variables[var_name]
            except KeyError:
                continue
            new_ub = f_eff * float(e_var.ub) if e_var.ub is not None else 0.0
            cap = model.problem.Constraint(
                e_var, lb=0, ub=new_ub,
                name=f"kd_e_antenna_{gene_id}{suffix}",
            )
            model.add_cons_vars([cap])
            added.append(cap)

    model.solver.update()
    return added


# ---------------------------------------------------------------------------
# LLE test driver
# ---------------------------------------------------------------------------

def simulate_lle_test(
    build_model_fn,
    photon_levels: List[float],
    genes_to_test: Dict[str, str],
    kcat_mw: Dict[str, float],
    cfg: Optional[AllocationConfig] = None,
    kd_fractions: List[float] = (0.0, 0.10, 0.50),
    is_diel: bool = True,
) -> Dict:
    """Scan WT vs CRISPRi-KD biomass across a photon gradient.

    Parameters
    ----------
    build_model_fn : callable(photon: float) → cobra.Model
        Returns a fresh model at this photon. Should NOT yet have the
        allocation overlay applied — this driver applies it itself so each
        photon gets the correct antenna floor.
    photon_levels : list of float
    genes_to_test : dict mapping a display label → gene_id
    kcat_mw : dict, base reaction id → kcat_MW
    cfg : AllocationConfig
    kd_fractions : list of fraction-of-native values (0.0 = full KO, 1.0 = WT)
    is_diel : bool

    Returns
    -------
    {"wt": {photon: biomass}, "kd": {gene_id: {fraction: {photon: biomass}}}}
    """
    cfg = cfg or AllocationConfig()
    out = {
        "wt": {},
        "kd": {gid: {f: {} for f in kd_fractions} for gid in genes_to_test.values()},
        "config": cfg,
    }

    for ph in photon_levels:
        model = build_model_fn(ph)
        add_proteome_allocation_constraints(
            model, kcat_mw,
            photon_day=ph, photon_night=0.0,
            cfg=cfg, is_diel=is_diel,
        )

        sol = model.optimize()
        wt_bio = sol.objective_value if sol.status == "optimal" else 0.0
        out["wt"][ph] = wt_bio

        if wt_bio < 1e-9:
            for gid in genes_to_test.values():
                for f in kd_fractions:
                    out["kd"][gid][f][ph] = 0.0
            continue

        wt_fluxes = sol.fluxes.to_dict()
        for _, gid in genes_to_test.items():
            e_native = compute_native_enzyme_mass(model, gid, kcat_mw, wt_fluxes)
            for f in kd_fractions:
                with model:
                    apply_crispri_kd(
                        model, gid, f, kcat_mw,
                        e_native=e_native, wt_fluxes=wt_fluxes,
                    )
                    sol_kd = model.optimize()
                    bio_kd = sol_kd.objective_value if sol_kd.status == "optimal" else 0.0
                out["kd"][gid][f][ph] = bio_kd

    return out


def print_lle_table(result: Dict, genes_to_test: Dict[str, str]):
    """Pretty-print the WT and KD response curves."""
    photons = sorted(result["wt"].keys())
    print("\n" + "=" * 70)
    print(f"{'photon':>14s}  " + "  ".join(f"{int(p):>6d}" for p in photons))
    print(f"{'WT biomass':>14s}  " +
          "  ".join(f"{result['wt'][p]:>6.3f}" for p in photons))
    print("-" * 70)
    for label, gid in genes_to_test.items():
        print(f"\n  {label}  (= {gid})")
        for f in sorted(result["kd"][gid].keys()):
            by_ph = result["kd"][gid][f]
            ratios = ["  --  " if result["wt"][p] < 1e-9
                      else f"{by_ph[p] / result['wt'][p]:>6.3f}"
                      for p in photons]
            print(f"    f={f:.2f}:        " + "  ".join(ratios))
    print("=" * 70)
