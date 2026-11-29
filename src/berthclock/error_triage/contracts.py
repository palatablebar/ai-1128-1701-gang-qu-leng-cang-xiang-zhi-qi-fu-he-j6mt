from dataclasses import dataclass


# 三类整改去向：送复训、退回单据源、留待核。
ROUTE_RETRAIN = 'retrain_model'
ROUTE_RETURN_SOURCE = 'return_to_source'
ROUTE_HOLD = 'hold_for_review'

TRIAGE_ROUTES = (ROUTE_RETRAIN, ROUTE_RETURN_SOURCE, ROUTE_HOLD)

# 关卡原因：任一版缺对应回执，或两版实绩不同。
GATE_MISSING_RECEIPT = 'missing_receipt'
GATE_ACTUALS_DIVERGE = 'actuals_diverge'

# 分流依据。
BASIS_HOLDOUT_BIAS = 'holdout_systematic_bias'
BASIS_READING_DOMINANT = 'reading_correction_dominant'
BASIS_MODEL_RESIDUAL = 'model_residual_dominant'
BASIS_OFFSET_UNRESOLVED = 'offsetting_unresolved'
BASIS_NO_MEASURED_CORRECTION = 'no_measured_correction'
BASIS_NEAR_TIE = 'near_tie_needs_review'


@dataclass(frozen=True, slots=True)
class ReadingAttribution:
    """单个读数字段从原版到更正版对预测的贡献。"""
    signal: str
    delta: float
    measured: bool
    imputation_only: bool

    def serialize(self):
        return {'signal': self.signal, 'delta': round(self.delta, 6),
                'measured': self.measured, 'imputation_only': self.imputation_only}


@dataclass(frozen=True, slots=True)
class TriageCase:
    """一张错单的完整判定证据。"""
    key: str
    original_edition: int
    corrected_edition: int
    gate: str | None
    route: str
    # 读数影响（实测更正部分与补值部分分开）。
    reading_impact: float
    measured_impact: float
    imputation_impact: float
    # 模型残差：更正版原模型预测减回执实绩；残差均值方向按 预测-实绩。
    model_residual: float | None
    original_forecast: float | None
    corrected_forecast: float | None
    actual: float | None
    components: tuple[ReadingAttribution, ...]
    basis: tuple[str, ...]

    def serialize(self):
        return {
            'key': self.key,
            'editions': {'from': self.original_edition, 'to': self.corrected_edition},
            'gate': self.gate,
            'route': self.route,
            'reading_impact': round(self.reading_impact, 6),
            'measured_impact': round(self.measured_impact, 6),
            'imputation_impact': round(self.imputation_impact, 6),
            'model_residual': None if self.model_residual is None else round(self.model_residual, 6),
            'forecasts': {
                'original': None if self.original_forecast is None else round(self.original_forecast, 6),
                'corrected': None if self.corrected_forecast is None else round(self.corrected_forecast, 6),
            },
            'actual': self.actual,
            'components': [item.serialize() for item in self.components],
            'basis': list(self.basis),
        }


@dataclass(frozen=True, slots=True)
class HoldoutBiasEvidence:
    """独立留出样本对模型系统性偏差的判断。"""
    count: int
    mean_residual: float | None
    mean_absolute_error: float | None
    baseline_error: float | None
    systematic: bool
    reason: str

    def serialize(self):
        return {
            'count': self.count,
            'mean_residual': None if self.mean_residual is None else round(self.mean_residual, 6),
            'mean_absolute_error': None if self.mean_absolute_error is None else round(self.mean_absolute_error, 6),
            'baseline_error': self.baseline_error,
            'systematic_bias': self.systematic,
            'reason': self.reason,
        }


@dataclass(frozen=True, slots=True)
class TriageReport:
    cases: tuple[TriageCase, ...]
    holdout: HoldoutBiasEvidence
    route_counts: dict[str, int]

    def serialize(self):
        return {
            'routes': dict(sorted(self.route_counts.items())),
            'holdout': self.holdout.serialize(),
            'cases': [case.serialize() for case in self.cases],
        }
