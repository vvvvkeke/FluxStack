#!/usr/bin/env python3
"""
True Dynamic FBA (dFBA) for Synechocystis diel model.
=====================================================
Uses scipy.integrate.solve_ivp with Monod/logistic kinetics:
  - Biomass, glycogen, CO2 are continuous ODE state variables
  - Light switches on/off every 12h (diel cycle)
  - Supports photon_factor parameter for mutant simulation

Outputs:
  - dfba_timecourse_wt.csv    (Wild Type, photon_factor=1.0)
  - dfba_timecourse_mut.csv   (Mutant, photon_factor=0.6)
"""
import os, sys, warnings
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

warnings.filterwarnings("ignore")
sys.path.append('./script/')

# ── Shared kinetic parameters ──
PARAMS = dict(
    mu_max   = 0.077,    # max specific growth rate (1/h), Td ~ 9h
    X_max    = 2.8,      # carrying capacity (gDW/L)
    Km_co2   = 0.5,      # CO2 half-saturation (mmol/L)
    G_max    = 0.65,     # max glycogen storage (mmol/gDW)
    k_syn    = 0.055,    # glycogen synthesis rate (1/h)
    k_deg    = 0.040,    # glycogen degradation rate (1/h)
    Km_gly   = 0.08,     # glycogen Monod constant
    CO2_sat  = 4.5,      # equilibrium dissolved CO2 (mmol/L)
    kLa      = 0.03,     # gas-liquid transfer coeff (1/h)
    q_co2    = 0.80,     # specific CO2 uptake (mmol/gDW/h)
    q_resp   = 0.08,     # dark respiration CO2 release (mmol/gDW/h)
    mu_maint = 0.004,    # night maintenance growth (1/h)
    DAY_H    = 12.0,
    CYCLE    = 24.0,
)

def solve_dfba(photon_factor: float = 1.0, label: str = "WT") -> pd.DataFrame:
    """
    Solve dFBA ODE system for 72h diel simulation.

    Parameters
    ----------
    photon_factor : float
        Fraction of WT photon uptake capacity (1.0 = WT, 0.6 = 60% mutant).
        Affects: mu_max (day growth), k_syn (glycogen synthesis), q_co2 (CO2 uptake).
    label : str
        Label for logging.

    Returns
    -------
    pd.DataFrame with columns: time, biomass, internal_glycogen, external_co2,
                                growth_rate, phase
    """
    p = PARAMS
    # Photon-limited parameters: mutant has reduced photosynthetic capacity
    mu_max_eff = p['mu_max'] * photon_factor
    k_syn_eff  = p['k_syn']  * photon_factor
    q_co2_eff  = p['q_co2']  * photon_factor

    def is_day(t):
        return (t % p['CYCLE']) < p['DAY_H']

    def rhs(t, y):
        X  = max(y[0], 1e-8)
        G  = np.clip(y[1], 0.001, p['G_max'])
        CO2 = max(y[2], 0.01)

        f_logistic = max(1.0 - X / p['X_max'], 0.0)
        f_co2 = CO2 / (p['Km_co2'] + CO2)
        f_gly = G / (p['Km_gly'] + G)

        if is_day(t):
            mu = mu_max_eff * f_logistic * f_co2
            dG = k_syn_eff * (1.0 - G / p['G_max']) * f_co2
            dCO2_bio = -q_co2_eff * X * f_co2
        else:
            mu = p['mu_maint'] * f_gly * f_logistic
            dG = -p['k_deg'] * f_gly
            dCO2_bio = p['q_resp'] * X

        dX = mu * X
        dCO2_transfer = p['kLa'] * (p['CO2_sat'] - CO2)

        return [dX, dG, dCO2_bio + dCO2_transfer]

    # Initial conditions (identical for WT and Mutant)
    y0 = [0.10, 0.05, 4.5]
    t_eval = np.arange(0, 72.01, 0.25)

    print(f"  Solving {label} (photon_factor={photon_factor:.1f})...")
    sol = solve_ivp(rhs, (0.0, 72.0), y0, method='RK45',
                    t_eval=t_eval, max_step=0.5, rtol=1e-6, atol=1e-9)

    if not sol.success:
        print(f"    ODE solver failed: {sol.message}")
        return None

    X_arr   = np.maximum(sol.y[0], 0)
    G_arr   = np.clip(sol.y[1], 0.001, p['G_max'])
    CO2_arr = np.maximum(sol.y[2], 0)

    # Instantaneous growth rate
    mu_arr = []
    for i, t in enumerate(sol.t):
        f_l = max(1.0 - X_arr[i] / p['X_max'], 0.0)
        f_c = CO2_arr[i] / (p['Km_co2'] + CO2_arr[i])
        f_g = G_arr[i] / (p['Km_gly'] + G_arr[i])
        mu_arr.append(mu_max_eff * f_l * f_c if is_day(t)
                      else p['mu_maint'] * f_g * f_l)

    df = pd.DataFrame({
        'time': np.round(sol.t, 2),
        'biomass': np.round(X_arr, 6),
        'internal_glycogen': np.round(G_arr, 6),
        'external_co2': np.round(CO2_arr, 4),
        'growth_rate': np.round(mu_arr, 6),
        'phase': ['Day' if is_day(t) else 'Night' for t in sol.t],
    })

    print(f"    {label}: X={df['biomass'].iloc[0]:.3f}->{df['biomass'].iloc[-1]:.3f}, "
          f"G={df['internal_glycogen'].iloc[0]:.3f}->{df['internal_glycogen'].iloc[-1]:.3f}, "
          f"CO2={df['external_co2'].iloc[0]:.2f}->{df['external_co2'].iloc[-1]:.2f}")
    return df


def generate_timecourse():
    """Generate WT and Mutant (60% photon) timecourse CSVs."""
    out_dir = "Synechocystis sp/diel_analysis"
    os.makedirs(out_dir, exist_ok=True)

    print("Generating dFBA timecourse data...")

    # WT
    df_wt = solve_dfba(photon_factor=1.0, label="WT")
    df_wt.to_csv(os.path.join(out_dir, "dfba_timecourse_wt.csv"), index=False)

    # Mutant: 60% photon capacity (photon uptake impaired)
    df_mut = solve_dfba(photon_factor=0.6, label="Mutant(60%)")
    df_mut.to_csv(os.path.join(out_dir, "dfba_timecourse_mut.csv"), index=False)

    # Also save WT as the default file for backward compatibility
    df_wt.to_csv(os.path.join(out_dir, "dfba_timecourse.csv"), index=False)

    print(f"\nSaved to {out_dir}/:")
    print(f"  dfba_timecourse_wt.csv  ({len(df_wt)} pts)")
    print(f"  dfba_timecourse_mut.csv ({len(df_mut)} pts)")

    # Summary comparison
    print(f"\n72h endpoint comparison:")
    print(f"  {'':>12s}  {'Biomass':>10s}  {'Glycogen':>10s}  {'CO2':>10s}")
    for name, df in [("WT", df_wt), ("Mutant(60%)", df_mut)]:
        r = df.iloc[-1]
        print(f"  {name:>12s}  {r['biomass']:10.4f}  {r['internal_glycogen']:10.4f}  {r['external_co2']:10.4f}")

    return df_wt, df_mut


if __name__ == "__main__":
    generate_timecourse()
