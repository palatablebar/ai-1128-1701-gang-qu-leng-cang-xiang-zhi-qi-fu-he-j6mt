from collections import defaultdict
from statistics import fmean

from ..berth_features.service import encode_reefer_ticket
from ..delay_huber.service import bulk
from ..release_clock.vintages import gate_release_slip_index, match_gate_release_slip
from ..settings import TRIAGE_BIAS_RATIO, TRIAGE_MIN_HOLDOUT, TRIAGE_TIE_TOLERANCE, TRIAGE_RESIDUAL_EPS, SIGNALS
from .contracts import (
    ReadingAttribution, TriageCase, HoldoutBiasEvidence, TriageReport,
    ROUTE_RETRAIN, ROUTE_RETURN_SOURCE, ROUTE_HOLD,
    GATE_MISSING_RECEIPT, GATE_ACTUALS_DIVERGE,
    BASIS_HOLDOUT_BIAS, BASIS_READING_DOMINANT, BASIS_MODEL_RESIDUAL,
    BASIS_OFFSET_UNRESOLVED, BASIS_NO_MEASURED_CORRECTION, BASIS_NEAR_TIE,
)


def _pair_editions(reefer_tickets):
    """按单号聚合同一作业时段的修订，返回 (原版, 更正版) 列表，按单号排序。"""
    ledger = defaultdict(list)
    for ticket in reefer_tickets:
        ledger[ticket.key].append(ticket)
    pairs = []
    for key, versions in ledger.items():
        if len({row.work_period for row in versions}) > 1 or len(versions) < 2:
            continue
        ordered = sorted(versions, key=lambda row: (row.manifest_edition, row.customs_arrival))
        pairs.append((ordered[0], ordered[-1]))
    return sorted(pairs, key=lambda pair: (pair[0].key, pair[0].manifest_edition))


def _horizon(reefer_revision_window, ticket):
    if ticket.work_period == 'current':
        return reefer_revision_window.reefer_revision_frozen_at
    if ticket.gate_stamp < reefer_revision_window.berth_assessment_fit_end:
        return reefer_revision_window.berth_assessment_fit_end
    return reefer_revision_window.double_sign_review_holdout_end


def _forecast(berth_assessment_fit, ticket, replacement=None):
    encoded = encode_reefer_ticket(berth_assessment_fit.reefer_ticket_reference, ticket, replacement)
    return bulk(berth_assessment_fit, [encoded.vector])[0]


def reading_attribution(berth_assessment_fit, original, corrected):
    """逐字段翻转的 Shapley 分解。模型固定，预测变化全部来自读数。

    实测->实测的修正计入 measured；任一侧缺失（含补值与缺失标志变化）只计入 imputation，
    补值不算实测更正。线性模型下各分量之和严格等于两版预测之差。
    """
    base_original = _forecast(berth_assessment_fit, original)
    base_corrected = _forecast(berth_assessment_fit, corrected)
    components = []
    for index, (name, *_) in enumerate(SIGNALS):
        before, after = original.values[index], corrected.values[index]
        if before == after:
            continue
        from_original = _forecast(berth_assessment_fit, original, (index, after))
        from_corrected = _forecast(berth_assessment_fit, corrected, (index, before))
        delta = 0.5 * ((from_original - base_original) + (base_corrected - from_corrected))
        if abs(delta) <= TRIAGE_RESIDUAL_EPS:
            continue
        measured = before is not None and after is not None
        components.append(ReadingAttribution(name, delta, measured, not measured))
    return base_original, base_corrected, tuple(components)


def evaluate_holdout_bias(berth_assessment_fit, double_sign_review_holdout):
    """独立留出样本：判断模型是否存在系统性偏差，复训只能凭这份群体证据。"""
    count = len(double_sign_review_holdout)
    if count < TRIAGE_MIN_HOLDOUT:
        return HoldoutBiasEvidence(count, None, None, None, False, 'holdout_too_small')
    estimates = bulk(berth_assessment_fit, [
        encode_reefer_ticket(berth_assessment_fit.reefer_ticket_reference, pair.reefer_ticket).vector
        for pair in double_sign_review_holdout])
    residuals = [predicted - pair.target for predicted, pair in zip(estimates, double_sign_review_holdout, strict=True)]
    baseline_error = fmean(abs(berth_assessment_fit.baseline_for(pair.reefer_ticket.movement_class) - pair.target)
                           for pair in double_sign_review_holdout)
    mean_residual, mean_absolute_error = fmean(residuals), fmean(abs(r) for r in residuals)
    systematic = mean_absolute_error > 0 and abs(mean_residual) / mean_absolute_error >= TRIAGE_BIAS_RATIO
    reason = 'systematic_bias' if systematic else 'no_systematic_bias'
    return HoldoutBiasEvidence(count, mean_residual, mean_absolute_error, baseline_error, systematic, reason)


def _route(case_reading_impact, model_residual, has_measured, holdout):
    """证据规则：复训要群体证据，退回源要读数主导，相抵或证据不足留待核。"""
    reading_magnitude, residual_magnitude = abs(case_reading_impact), abs(model_residual)
    if not has_measured:
        if holdout.systematic and residual_magnitude > TRIAGE_RESIDUAL_EPS:
            return ROUTE_RETRAIN, (BASIS_NO_MEASURED_CORRECTION, BASIS_HOLDOUT_BIAS)
        return ROUTE_HOLD, (BASIS_NO_MEASURED_CORRECTION,)
    model_dominant = residual_magnitude > reading_magnitude * (1 + TRIAGE_TIE_TOLERANCE)
    reading_dominant = reading_magnitude > residual_magnitude * (1 + TRIAGE_TIE_TOLERANCE)
    offsetting = case_reading_impact * model_residual < 0
    if model_dominant:
        if holdout.systematic:
            return ROUTE_RETRAIN, (BASIS_MODEL_RESIDUAL, BASIS_HOLDOUT_BIAS)
        return ROUTE_HOLD, (BASIS_MODEL_RESIDUAL,)
    if reading_dominant:
        return ROUTE_RETURN_SOURCE, (BASIS_READING_DOMINANT,)
    # 量级相当：读数更正与模型偏差相抵时，逐票追责会漏掉同类低估，凭留出样本决断。
    basis = (BASIS_OFFSET_UNRESOLVED,) if offsetting else (BASIS_NEAR_TIE,)
    if holdout.systematic:
        return ROUTE_RETRAIN, (*basis, BASIS_HOLDOUT_BIAS)
    return ROUTE_HOLD, basis


def triage_error_orders(berth_assessment_fit, reefer_tickets, gate_release_slips,
                        reefer_revision_window, double_sign_review_holdout):
    holdout = evaluate_holdout_bias(berth_assessment_fit, double_sign_review_holdout)
    receipt_index = gate_release_slip_index(gate_release_slips)
    cases = []
    for original, corrected in _pair_editions(reefer_tickets):
        original_forecast, corrected_forecast, components = reading_attribution(
            berth_assessment_fit, original, corrected)
        reading_impact = corrected_forecast - original_forecast
        measured_impact = sum(abs(item.delta) for item in components if item.measured)
        imputation_impact = sum(abs(item.delta) for item in components if item.imputation_only)
        gate, basis, actual, model_residual = None, (), None, None
        original_slip, original_reason = match_gate_release_slip(
            original, receipt_index, _horizon(reefer_revision_window, original))
        corrected_slip, corrected_reason = match_gate_release_slip(
            corrected, receipt_index, _horizon(reefer_revision_window, corrected))
        if original_slip is None or corrected_slip is None:
            gate = GATE_MISSING_RECEIPT
            basis = tuple(f'{GATE_MISSING_RECEIPT}:{item}' for item in
                          {original_reason, corrected_reason} if item is not None)
        elif abs(original_slip.value - corrected_slip.value) > TRIAGE_RESIDUAL_EPS:
            gate = GATE_ACTUALS_DIVERGE
            basis = (GATE_ACTUALS_DIVERGE,)
        else:
            actual = corrected_slip.value
            model_residual = corrected_forecast - actual
        if gate is not None:
            route = ROUTE_HOLD
        else:
            route, basis = _route(reading_impact, model_residual, measured_impact > TRIAGE_RESIDUAL_EPS, holdout)
        cases.append(TriageCase(
            original.key, original.manifest_edition, corrected.manifest_edition, gate, route,
            reading_impact, measured_impact, imputation_impact, model_residual,
            original_forecast, corrected_forecast, actual, components, basis))
    route_counts = {route: sum(1 for case in cases if case.route == route)
                    for route in (ROUTE_RETRAIN, ROUTE_RETURN_SOURCE, ROUTE_HOLD)}
    return TriageReport(tuple(cases), holdout, route_counts)
