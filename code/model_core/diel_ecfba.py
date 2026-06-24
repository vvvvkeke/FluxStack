#!/usr/bin/env python3
"""
Diel Enzyme-Constrained FBA for Synechocystis sp. PCC 6803
===========================================================

Two-Phase Coupled FBA (Day + Night) with enzyme kinetics constraints,
glycogen storage pool linkage, and high-throughput gene knockout scanning.

Method: Static two-phase matrix coupling (NOT dynamic ODE-based dFBA).
Reference: Shameer et al. (2019) "Computational analysis of the productivity
           potential of CAM", Nature Plants.

Architecture:
  SuperModel = Day_phase ∪ Night_phase ∪ Storage_Pool ∪ Linking_Constraints
  - Day:   photon ON, CO2 fixation, glycogen synthesis
  - Night: photon OFF, glycogen degradation, respiration
  - Link:  glycogen_Day_produced >= glycogen_Night_consumed (via storage pool)
  - EC:    both phases share independent enzyme pool constraints (ub=0.5 each)
  - Obj:   max( f_day * Biomass_Day + f_night * Biomass_Night )

Author: Auto-generated for Synechocystis ecGEM (iSynCJ816)
"""

import os
import sys
import json
import copy
import numpy as np
import pandas as pd
import cobra
from cobra import Model, Reaction, Metabolite, Gene
from cobra.manipulation import knock_out_model_genes
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import logging
import warnings

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# PART 0: Dummy Initialization / Model Loader
# ============================================================================
# >>> 将此处替换为你自己的 base_model 加载方式 <<<

sys.path.append('./script/')

def load_ec_model(model_json: str = "Synechocystis sp/ecGEM_irr_enz_constraint.json") -> Model:
    """
    加载酶约束代谢模型 (ecGEM)。
    Load the enzyme-constrained GEM. The JSON contains kcat_MW per reaction
    and a global enzyme_constraint (lb=0, ub=0.5).

    Returns:
        cobra.Model with enzyme pool constraint already applied.
    """
    from ECMpy_function import get_enzyme_constraint_model
    model = get_enzyme_constraint_model(model_json)
    model.objective = "BIOMASS_Ec_SynAuto_1"
    return model


def load_ec_model_raw(model_json: str = "Synechocystis sp/ecGEM_irr_enz_constraint.json") -> Tuple[Model, dict]:
    """
    加载模型并返回 JSON 字典（用于提取 kcat_MW 和酶约束参数）。
    Load model and return the raw JSON dict for kcat_MW extraction.
    """
    from ECMpy_function import get_enzyme_constraint_model
    model = get_enzyme_constraint_model(model_json)
    model.objective = "BIOMASS_Ec_SynAuto_1"
    with open(model_json) as f:
        model_dict = json.load(f)
    return model, model_dict


# ============================================================================
# PART 1: Configuration — 蓝藻昼夜模型参数
# ============================================================================

class DielConfig:
    """昼夜模型的所有可调参数集中管理。"""

    # --- 光周期 (Photoperiod) ---
    DAY_HOURS: float = 12.0       # 白天时长 (h)
    NIGHT_HOURS: float = 12.0     # 黑夜时长 (h)

    # --- 光子输入 (Photon flux) ---
    PHOTON_UPTAKE_DAY: float = 1000.0   # 白天光子上限 (µmol/gDW/h)
    PHOTON_UPTAKE_NIGHT: float = 0.0    # 黑夜光子 = 0

    # --- CO2 / 自养条件 ---
    CO2_UPTAKE: float = 3.7       # CO2 吸收上限 (mmol/gDW/h), from iSynCJ816 paper

    # --- 酶约束 (Enzyme constraint) ---
    ENZYME_POOL_UB: float = 0.5   # 总蛋白质预算上限 (from ecGEM JSON)

    # --- 存储池代谢物 (Storage pool metabolites) ---
    # 蓝藻白天固碳 → 糖原; 夜间降解糖原 → 维持代谢
    STORAGE_METABOLITES: List[str] = [
        "glycogen_c",     # 主要碳储存
        "atp_c",          # 能量载体 (允许少量跨期转移)
        "nadph_c",        # 还原力
    ]

    # --- 生物量反应 ---
    BIOMASS_RXN: str = "BIOMASS_Ec_SynAuto_1"

    # --- 光子交换反应 (irreversible model: _reverse = uptake) ---
    PHOTON_UPTAKE_RXN: str = "EX_photon_e_reverse"

    # --- 基因必需性阈值 ---
    ESSENTIALITY_THRESHOLD: float = 0.01  # growth_ratio < 1% WT → essential

    # --- 夜间最低维持代谢 (Night maintenance) ---
    # 生物学依据: 蓝藻在黑暗中必须维持基本代谢活性才能存活。
    # 设置 Night biomass >= NIGHT_MAINTENANCE_FRACTION * Day biomass
    # 文献参考: Synechocystis 暗期呼吸速率约为光期生长的 5-15%
    NIGHT_MAINTENANCE_FRACTION: float = 0.10  # Night biomass >= 10% of Day biomass


# ============================================================================
# PART 2: Two-Phase Coupled Model Builder
# ============================================================================

class DielModelBuilder:
    """
    构建昼夜两阶段耦合超级模型 (Two-Phase Coupled Super-Model)。

    数学原理:
    =========
    原始 ecGEM 有 S·v = 0, v_lb <= v <= v_ub, Σ(v_i / kcat_MW_i) <= E_pool

    超级模型将其扩展为:
      [ S_day    0   ] [ v_day   ]   [ 0 ]
      [   0   S_night] [ v_night ] = [ 0 ]
      +  糖原连接约束:  glycogen_produced_day >= glycogen_consumed_night
      +  酶约束_day:    Σ(v_day_i / kcat_MW_i) <= E_pool
      +  酶约束_night:  Σ(v_night_i / kcat_MW_i) <= E_pool

    目标函数:
      max  f_day * Biomass_Day + f_night * Biomass_Night
      其中 f_day = DAY_HOURS/24, f_night = NIGHT_HOURS/24
    """

    def __init__(self, base_model: Model, model_dict: dict, config: DielConfig = None):
        """
        Parameters
        ----------
        base_model : cobra.Model
            已加载酶约束的 ecGEM (含 enzyme pool constraint)
        model_dict : dict
            原始 JSON 字典, 用于提取 kcat_MW 值
        config : DielConfig
            昼夜模型参数配置
        """
        self.base_model = base_model
        self.model_dict = model_dict
        self.config = config or DielConfig()
        self.diel_model: Optional[Model] = None

        # 提取 kcat_MW 映射: reaction_id -> kcat_MW
        self._kcat_mw = {}
        for r in model_dict['reactions']:
            if r.get('kcat_MW'):
                self._kcat_mw[r['id']] = float(r['kcat_MW'])

        # 提取酶约束参数
        self._ec_params = model_dict['enzyme_constraint']

    def build(self) -> Model:
        """
        构建完整的昼夜耦合模型。
        Build the complete diel coupled model.

        Pipeline:
          1. 创建空超级模型
          2. 添加 Day phase (所有反应/代谢物/基因 + _Day 后缀)
          3. 添加 Night phase (所有反应/代谢物/基因 + _Night 后缀)
          4. 添加 Storage Pool (糖原等代谢物的跨期连接)
          5. 设置边界条件 (光子、CO2)
          6. 添加酶约束 (Day + Night 各自独立)
          7. 设置联合优化目标
        """
        logger.info("Building diel coupled model...")

        # Step 1: 创建空超级模型
        self.diel_model = Model("Synechocystis_Diel_ecFBA")

        # Step 2 & 3: 添加 Day 和 Night phases
        self._add_phase("Day")
        self._add_phase("Night")
        logger.info(f"  Phases added: {len(self.diel_model.reactions)} reactions, "
                     f"{len(self.diel_model.metabolites)} metabolites, "
                     f"{len(self.diel_model.genes)} genes")

        # Step 4: 添加 Storage Pool 连接
        self._add_storage_pool()
        logger.info(f"  Storage pool added for: {self.config.STORAGE_METABOLITES}")

        # Step 5: 设置边界条件
        self._set_boundary_conditions()
        logger.info("  Boundary conditions set (photon, CO2)")

        # Step 6: 添加酶约束
        self._add_enzyme_constraints()
        logger.info("  Enzyme constraints added (Day + Night)")

        # Step 7: 设置联合优化目标
        self._set_diel_objective()
        logger.info("  Objective set: max(f_day*Bio_Day + f_night*Bio_Night)")

        # 验证
        sol = self.diel_model.optimize()
        if sol.status == 'optimal':
            logger.info(f"  WT diel biomass = {sol.objective_value:.6f}")
        else:
            logger.warning(f"  WT optimization status: {sol.status}")

        return self.diel_model

    def _add_phase(self, phase: str) -> None:
        """
        将 base_model 的所有反应、代谢物、基因复制到超级模型中,
        并添加 _{phase} 后缀。保留 GPR 规则和基因关联。

        关键: 与 diel_models 库不同, 我们手动复制以保留 Gene 对象,
        这样后续的基因敲除才能正确传播到两个 phase。
        """
        base = self.base_model

        # 1) 创建 phase-specific 代谢物
        met_map = {}  # old_id -> new Metabolite
        for met in base.metabolites:
            new_met = Metabolite(
                id=f"{met.id}_{phase}",
                name=f"{met.name} {phase}",
                formula=met.formula,
                charge=met.charge,
                compartment=f"{met.compartment}_{phase}"
            )
            met_map[met.id] = new_met

        # 2) 创建 phase-specific 反应 (保留 GPR)
        new_reactions = []
        for rxn in base.reactions:
            new_rxn = Reaction(
                id=f"{rxn.id}_{phase}",
                name=f"{rxn.name} {phase}" if rxn.name else "",
                subsystem=rxn.subsystem,
                lower_bound=rxn.lower_bound,
                upper_bound=rxn.upper_bound
            )
            # 添加代谢物及其化学计量系数
            stoich = {}
            for met, coeff in rxn.metabolites.items():
                stoich[met_map[met.id]] = coeff
            new_rxn.add_metabolites(stoich)

            # 保留 GPR 规则 — 使用原始基因 ID (不加后缀)
            # 这样同一个基因同时控制 Day 和 Night 的对应反应
            if rxn.gene_reaction_rule:
                new_rxn.gene_reaction_rule = rxn.gene_reaction_rule

            new_reactions.append(new_rxn)

        self.diel_model.add_reactions(new_reactions)

        # 3) 注册 compartments
        for comp_id, comp_name in base.compartments.items():
            self.diel_model._compartments[f"{comp_id}_{phase}"] = f"{comp_name} {phase}"

    def _add_storage_pool(self) -> None:
        """
        创建 Storage Pool 连接机制。

        数学实现:
        =========
        对于每个存储代谢物 M (如 glycogen_c):
          1. 创建 M_sp (storage pool 中的虚拟代谢物)
          2. 创建 Day→SP 反应:  M_Day → M_sp  (白天存储)
          3. 创建 SP→Night 反应: M_sp → M_Night (夜间消耗)

        稳态约束自动保证: Day_stored = Night_consumed
        (因为 M_sp 的质量守恒: inflow = outflow)

        对于糖原, 这意味着:
          GLCS1_Day (合成) → glycogen_c_Day → glycogen_c_sp → glycogen_c_Night → GLCP_Night (降解)
        """
        self.diel_model._compartments["sp"] = "Storage Pool"

        for met_id in self.config.STORAGE_METABOLITES:
            # 创建 storage pool 代谢物
            sp_met = Metabolite(
                id=f"{met_id}_sp",
                name=f"{met_id} storage pool",
                compartment="sp"
            )

            # Day → Storage Pool
            day_to_sp = Reaction(
                id=f"SP_{met_id}_day_to_pool",
                name=f"{met_id} Day to Storage Pool",
                lower_bound=0.0,       # 只允许 Day → SP 方向
                upper_bound=999999.0
            )
            day_met = self.diel_model.metabolites.get_by_id(f"{met_id}_Day")
            day_to_sp.add_metabolites({day_met: -1.0, sp_met: 1.0})

            # Storage Pool → Night
            sp_to_night = Reaction(
                id=f"SP_{met_id}_pool_to_night",
                name=f"{met_id} Storage Pool to Night",
                lower_bound=0.0,       # 只允许 SP → Night 方向
                upper_bound=999999.0
            )
            night_met = self.diel_model.metabolites.get_by_id(f"{met_id}_Night")
            sp_to_night.add_metabolites({sp_met: -1.0, night_met: 1.0})

            self.diel_model.add_reactions([day_to_sp, sp_to_night])

        # 关闭 Day phase 的糖原 sink (不允许白天浪费糖原)
        if self.diel_model.reactions.has_id("SK_glycogen_c_Day"):
            self.diel_model.reactions.get_by_id("SK_glycogen_c_Day").bounds = (0, 0)
        # 关闭 Night phase 的糖原 sink
        if self.diel_model.reactions.has_id("SK_glycogen_c_Night"):
            self.diel_model.reactions.get_by_id("SK_glycogen_c_Night").bounds = (0, 0)

    def _set_boundary_conditions(self) -> None:
        """
        设置昼夜边界条件。

        Day phase:
          - 光子吸收: EX_photon_e_reverse_Day ub = PHOTON_UPTAKE_DAY
          - CO2 吸收: EX_co2_e_reverse_Day ub = CO2_UPTAKE (自养)
          - 葡萄糖: 关闭 (自养条件)

        Night phase:
          - 光子吸收: EX_photon_e_reverse_Night ub = 0 (严格关闭!)
          - CO2: 允许释放 (呼吸), 关闭吸收
          - 葡萄糖: 关闭
        """
        cfg = self.config
        dm = self.diel_model

        # === Day phase ===
        # 光子
        if dm.reactions.has_id(f"{cfg.PHOTON_UPTAKE_RXN}_Day"):
            dm.reactions.get_by_id(f"{cfg.PHOTON_UPTAKE_RXN}_Day").upper_bound = cfg.PHOTON_UPTAKE_DAY

        # CO2 吸收
        if dm.reactions.has_id("EX_co2_e_reverse_Day"):
            dm.reactions.get_by_id("EX_co2_e_reverse_Day").upper_bound = cfg.CO2_UPTAKE

        # 关闭葡萄糖
        for rxn_id in ["EX_glc__D_e_Day", "EX_glc__D_e_reverse_Day",
                        "EX_glcglyc_e_Day", "EX_glcglyc_e_reverse_Day"]:
            if dm.reactions.has_id(rxn_id):
                dm.reactions.get_by_id(rxn_id).bounds = (0, 0)

        # === Night phase ===
        # 光子严格关闭
        if dm.reactions.has_id(f"{cfg.PHOTON_UPTAKE_RXN}_Night"):
            dm.reactions.get_by_id(f"{cfg.PHOTON_UPTAKE_RXN}_Night").bounds = (0, 0)
        # 也关闭 Night 的光子 export (无意义)
        if dm.reactions.has_id("EX_photon_e_Night"):
            dm.reactions.get_by_id("EX_photon_e_Night").bounds = (0, 0)

        # Night CO2: 关闭吸收, 允许释放 (呼吸产生 CO2)
        if dm.reactions.has_id("EX_co2_e_reverse_Night"):
            dm.reactions.get_by_id("EX_co2_e_reverse_Night").bounds = (0, 0)

        # 关闭葡萄糖
        for rxn_id in ["EX_glc__D_e_Night", "EX_glc__D_e_reverse_Night",
                        "EX_glcglyc_e_Night", "EX_glcglyc_e_reverse_Night"]:
            if dm.reactions.has_id(rxn_id):
                dm.reactions.get_by_id(rxn_id).bounds = (0, 0)

    def _add_enzyme_constraints(self) -> None:
        """
        为 Day 和 Night 各添加独立的酶总量约束。

        数学:
          Day:   Σ_i (v_Day_i_forward / kcat_MW_i) <= E_pool_ub
          Night: Σ_i (v_Night_i_forward / kcat_MW_i) <= E_pool_ub

        生物学依据: 蓝藻不可能在昼夜转换时瞬间重组所有蛋白质,
        因此两个阶段各自受限于相同的蛋白质预算上限。
        """
        dm = self.diel_model
        ec_ub = self._ec_params['upperbound']  # 0.5
        ec_lb = self._ec_params['lowerbound']  # 0

        for phase in ["Day", "Night"]:
            coefficients = {}
            for rxn_id_base, kcat_mw in self._kcat_mw.items():
                rxn_id = f"{rxn_id_base}_{phase}"
                if dm.reactions.has_id(rxn_id):
                    rxn = dm.reactions.get_by_id(rxn_id)
                    # 酶约束只作用于 forward variable (irreversible model)
                    coefficients[rxn.forward_variable] = 1.0 / kcat_mw

            if coefficients:
                constraint = dm.problem.Constraint(
                    0, lb=ec_lb, ub=ec_ub,
                    name=f"enzyme_pool_{phase}"
                )
                dm.add_cons_vars(constraint)
                dm.solver.update()
                constraint.set_linear_coefficients(coefficients=coefficients)
                logger.info(f"    {phase}: {len(coefficients)} reactions under enzyme constraint (ub={ec_ub})")

    def _set_diel_objective(self) -> None:
        """
        设置联合优化目标:
          max  (DAY_HOURS/24) * Biomass_Day + (NIGHT_HOURS/24) * Biomass_Night

        同时添加夜间维持约束:
          Biomass_Night >= NIGHT_MAINTENANCE_FRACTION * Biomass_Day

        数学形式:
          v_bio_night - α * v_bio_day >= 0  (α = NIGHT_MAINTENANCE_FRACTION)

        这迫使模型在白天合成足够的糖原, 以支撑夜间的最低代谢需求。
        """
        cfg = self.config
        dm = self.diel_model
        total_hours = cfg.DAY_HOURS + cfg.NIGHT_HOURS
        f_day = cfg.DAY_HOURS / total_hours
        f_night = cfg.NIGHT_HOURS / total_hours

        bio_day_id = f"{cfg.BIOMASS_RXN}_Day"
        bio_night_id = f"{cfg.BIOMASS_RXN}_Night"
        bio_day = dm.reactions.get_by_id(bio_day_id)
        bio_night = dm.reactions.get_by_id(bio_night_id)

        # 联合目标
        dm.objective = dm.problem.Objective(
            f_day * bio_day.flux_expression +
            f_night * bio_night.flux_expression,
            direction='max'
        )

        # 夜间维持约束: v_night >= α * v_day
        # 即: v_night - α * v_day >= 0
        alpha = cfg.NIGHT_MAINTENANCE_FRACTION
        if alpha > 0:
            night_maintenance = dm.problem.Constraint(
                bio_night.flux_expression - alpha * bio_day.flux_expression,
                lb=0,
                ub=None,
                name="night_maintenance_constraint"
            )
            dm.add_cons_vars(night_maintenance)
            logger.info(f"  Night maintenance: Bio_Night >= {alpha} * Bio_Day")


# ============================================================================
# PART 3: Gene Knockout Scanner — 高通量基因敲除
# ============================================================================

def diel_gene_knockout_scan(
    diel_model: Model,
    gene_ids: List[str] = None,
    config: DielConfig = None,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """
    在昼夜耦合模型上执行单基因敲除扫描。

    Parameters
    ----------
    diel_model : cobra.Model
        已构建好的昼夜耦合超级模型
    gene_ids : List[str], optional
        要扫描的基因列表。默认扫描所有基因。
    config : DielConfig
        配置参数
    n_jobs : int
        并行数 (当前实现为串行, 预留接口)

    Returns
    -------
    pd.DataFrame with columns:
        gene_id, wt_diel_biomass, ko_diel_biomass, growth_ratio,
        ko_day_biomass, ko_night_biomass, is_essential_diel
    """
    cfg = config or DielConfig()

    # 获取 WT biomass
    wt_sol = diel_model.optimize()
    if wt_sol.status != 'optimal':
        raise RuntimeError(f"WT diel model infeasible: {wt_sol.status}")
    wt_biomass = wt_sol.objective_value

    bio_day_id = f"{cfg.BIOMASS_RXN}_Day"
    bio_night_id = f"{cfg.BIOMASS_RXN}_Night"
    wt_day = wt_sol.fluxes.get(bio_day_id, 0)
    wt_night = wt_sol.fluxes.get(bio_night_id, 0)

    logger.info(f"WT diel biomass = {wt_biomass:.6f} (Day={wt_day:.4f}, Night={wt_night:.4f})")

    # 确定要扫描的基因
    if gene_ids is None:
        gene_ids = [g.id for g in diel_model.genes]
    logger.info(f"Scanning {len(gene_ids)} genes...")

    results = []
    for gene_id in tqdm(gene_ids, desc="Diel KO scan"):
        try:
            # 检查基因是否存在于 diel model 中
            # 孤儿基因 (无 GPR 关联) 不会被复制到 diel model
            diel_gene_ids = {g.id for g in diel_model.genes}
            if gene_id not in diel_gene_ids:
                # 基因不在模型中 → KO 无效果 → 等同于 WT
                results.append({
                    'gene_id': gene_id,
                    'wt_diel_biomass': wt_biomass,
                    'ko_diel_biomass': wt_biomass,
                    'growth_ratio': 1.0,
                    'ko_day_biomass': wt_day,
                    'ko_night_biomass': wt_night,
                    'is_essential_diel': False,
                })
                continue

            with diel_model:
                # 基因敲除: 因为 GPR 使用原始基因 ID (无后缀),
                # cobra 会自动关闭 Day 和 Night 中所有受该基因控制的反应
                knock_out_model_genes(diel_model, [gene_id])
                sol = diel_model.optimize()

                if sol.status == 'optimal':
                    ko_biomass = sol.objective_value
                    ko_day = sol.fluxes.get(bio_day_id, 0)
                    ko_night = sol.fluxes.get(bio_night_id, 0)
                else:
                    ko_biomass = 0.0
                    ko_day = 0.0
                    ko_night = 0.0

            ratio = ko_biomass / wt_biomass if wt_biomass > 0 else 0.0
            results.append({
                'gene_id': gene_id,
                'wt_diel_biomass': wt_biomass,
                'ko_diel_biomass': ko_biomass,
                'growth_ratio': ratio,
                'ko_day_biomass': ko_day,
                'ko_night_biomass': ko_night,
                'is_essential_diel': ratio < cfg.ESSENTIALITY_THRESHOLD,
            })
        except Exception as e:
            logger.warning(f"Error scanning {gene_id}: {e}")
            results.append({
                'gene_id': gene_id,
                'wt_diel_biomass': wt_biomass,
                'ko_diel_biomass': 0.0,
                'growth_ratio': 0.0,
                'ko_day_biomass': 0.0,
                'ko_night_biomass': 0.0,
                'is_essential_diel': True,
            })

    return pd.DataFrame(results)


def continuous_light_knockout_scan(
    base_model: Model,
    gene_ids: List[str] = None,
    config: DielConfig = None,
) -> pd.DataFrame:
    """
    在连续光照 (CL) 模型上执行单基因敲除扫描, 作为对照。

    Parameters
    ----------
    base_model : cobra.Model
        原始 ecGEM (连续光照条件)
    gene_ids : List[str]
        要扫描的基因列表
    config : DielConfig
        配置参数

    Returns
    -------
    pd.DataFrame with columns:
        gene_id, wt_cl_biomass, ko_cl_biomass, growth_ratio_cl, is_essential_cl
    """
    cfg = config or DielConfig()

    # 设置连续光照条件
    with base_model:
        base_model.objective = cfg.BIOMASS_RXN
        if base_model.reactions.has_id(cfg.PHOTON_UPTAKE_RXN):
            base_model.reactions.get_by_id(cfg.PHOTON_UPTAKE_RXN).upper_bound = cfg.PHOTON_UPTAKE_DAY

        wt_sol = base_model.optimize()
        wt_biomass = wt_sol.objective_value if wt_sol.status == 'optimal' else 0.0
        logger.info(f"WT CL biomass = {wt_biomass:.6f}")

        if gene_ids is None:
            gene_ids = [g.id for g in base_model.genes]

        results = []
        for gene_id in tqdm(gene_ids, desc="CL KO scan"):
            try:
                with base_model:
                    knock_out_model_genes(base_model, [gene_id])
                    sol = base_model.optimize()
                    ko_biomass = sol.objective_value if sol.status == 'optimal' else 0.0

                ratio = ko_biomass / wt_biomass if wt_biomass > 0 else 0.0
                results.append({
                    'gene_id': gene_id,
                    'wt_cl_biomass': wt_biomass,
                    'ko_cl_biomass': ko_biomass,
                    'growth_ratio_cl': ratio,
                    'is_essential_cl': ratio < cfg.ESSENTIALITY_THRESHOLD,
                })
            except Exception as e:
                results.append({
                    'gene_id': gene_id,
                    'wt_cl_biomass': wt_biomass,
                    'ko_cl_biomass': 0.0,
                    'growth_ratio_cl': 0.0,
                    'is_essential_cl': True,
                })

    return pd.DataFrame(results)


# ============================================================================
# PART 4: Dark-Induced Lethal Gene Identification
# ============================================================================

def identify_dark_induced_lethal_genes(
    diel_results: pd.DataFrame,
    cl_results: pd.DataFrame,
    threshold: float = 0.01,
) -> pd.DataFrame:
    """
    通过对比 Diel vs CL 结果, 找出 "暗期条件致死" 基因。

    Dark-induced lethal gene 定义:
      - 在连续光照 (CL) 下: 非必需 (growth_ratio_cl >= threshold)
      - 在昼夜交替 (Diel) 下: 必需 (growth_ratio < threshold)

    这些基因只在需要夜间存活时才变得必需, 暗示它们参与:
      - 糖原合成/降解
      - 暗呼吸
      - 夜间维持代谢
    """
    merged = diel_results.merge(cl_results, on='gene_id', how='inner')

    # 分类
    merged['category'] = 'other'

    # 核心必需: 两种条件下都必需
    mask_both = (merged['growth_ratio'] < threshold) & (merged['growth_ratio_cl'] < threshold)
    merged.loc[mask_both, 'category'] = 'core_essential'

    # 暗期致死: CL 下存活, Diel 下致死
    mask_dark = (merged['growth_ratio'] < threshold) & (merged['growth_ratio_cl'] >= threshold)
    merged.loc[mask_dark, 'category'] = 'dark_induced_lethal'

    # 光期致死: Diel 下存活, CL 下致死 (理论上不太可能, 但检查)
    mask_light = (merged['growth_ratio'] >= threshold) & (merged['growth_ratio_cl'] < threshold)
    merged.loc[mask_light, 'category'] = 'light_specific_essential'

    # 非必需: 两种条件下都存活
    mask_none = (merged['growth_ratio'] >= threshold) & (merged['growth_ratio_cl'] >= threshold)
    merged.loc[mask_none, 'category'] = 'non_essential'

    # 统计
    logger.info("\n=== Gene Essentiality Classification ===")
    for cat in ['core_essential', 'dark_induced_lethal', 'light_specific_essential', 'non_essential', 'other']:
        n = (merged['category'] == cat).sum()
        if n > 0:
            logger.info(f"  {cat}: {n} genes")

    return merged


# ============================================================================
# PART 5: Main — 完整运行流程
# ============================================================================

def main():
    """
    完整运行流程:
      1. 加载 ecGEM
      2. 构建昼夜耦合模型
      3. 执行 Diel KO 扫描
      4. 执行 CL KO 扫描 (对照)
      5. 对比 → 找出暗期致死基因
      6. 保存结果
    """
    import argparse
    parser = argparse.ArgumentParser(description="Diel ecFBA for Synechocystis")
    parser.add_argument("--model_json", default="Synechocystis sp/ecGEM_irr_enz_constraint.json")
    parser.add_argument("--gene_list", default=None, help="Optional gene list file")
    parser.add_argument("--output_dir", default="Synechocystis sp/diel_analysis")
    parser.add_argument("--day_hours", type=float, default=12.0)
    parser.add_argument("--night_hours", type=float, default=12.0)
    parser.add_argument("--photon", type=float, default=1000.0)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # --- 配置 ---
    config = DielConfig()
    config.DAY_HOURS = args.day_hours
    config.NIGHT_HOURS = args.night_hours
    config.PHOTON_UPTAKE_DAY = args.photon

    # --- Step 1: 加载模型 ---
    logger.info("Loading ecGEM...")
    base_model, model_dict = load_ec_model_raw(args.model_json)

    # --- Step 2: 构建昼夜模型 ---
    builder = DielModelBuilder(base_model, model_dict, config)
    diel_model = builder.build()

    # --- 确定基因列表 ---
    if args.gene_list:
        with open(args.gene_list) as f:
            gene_ids = [l.strip() for l in f if l.strip()]
    else:
        gene_ids = [g.id for g in diel_model.genes]
    logger.info(f"Will scan {len(gene_ids)} genes")

    # --- Step 3: Diel KO 扫描 ---
    logger.info("\n=== Diel KO Scan ===")
    diel_results = diel_gene_knockout_scan(diel_model, gene_ids, config)
    diel_results.to_csv(os.path.join(args.output_dir, "diel_ko_results.csv"), index=False)

    # --- Step 4: CL KO 扫描 ---
    logger.info("\n=== Continuous Light KO Scan ===")
    # 重新加载 base model (避免状态污染)
    base_model_cl = load_ec_model(args.model_json)
    cl_results = continuous_light_knockout_scan(base_model_cl, gene_ids, config)
    cl_results.to_csv(os.path.join(args.output_dir, "cl_ko_results.csv"), index=False)

    # --- Step 5: 对比分析 ---
    logger.info("\n=== Identifying Dark-Induced Lethal Genes ===")
    comparison = identify_dark_induced_lethal_genes(diel_results, cl_results)
    comparison.to_csv(os.path.join(args.output_dir, "diel_vs_cl_comparison.csv"), index=False)

    # --- 输出暗期致死基因 ---
    dark_lethal = comparison[comparison['category'] == 'dark_induced_lethal']
    if len(dark_lethal) > 0:
        dark_lethal.to_csv(os.path.join(args.output_dir, "dark_induced_lethal_genes.csv"), index=False)
        logger.info(f"\nFound {len(dark_lethal)} dark-induced lethal genes:")
        for _, row in dark_lethal.iterrows():
            logger.info(f"  {row['gene_id']}: CL_ratio={row['growth_ratio_cl']:.3f}, "
                         f"Diel_ratio={row['growth_ratio']:.3f}")
    else:
        # 清除旧文件 (如果存在)
        stale = os.path.join(args.output_dir, "dark_induced_lethal_genes.csv")
        if os.path.exists(stale):
            os.remove(stale)
        logger.info("\nNo dark-induced lethal genes found.")

    logger.info(f"\nAll results saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
