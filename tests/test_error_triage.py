from dataclasses import replace
from datetime import timedelta

import pytest

from berthclock.reefer_tickets.contracts import GateReleaseSlip
from berthclock.error_triage.service import (
    triage_error_orders, reading_attribution, evaluate_holdout_bias, _pair_editions,
)
from berthclock.error_triage.contracts import (
    ROUTE_RETRAIN, ROUTE_RETURN_SOURCE, ROUTE_HOLD,
    GATE_MISSING_RECEIPT, GATE_ACTUALS_DIVERGE,
)
from berthclock.settings import TRIAGE_RESIDUAL_EPS


def _slip(ticket, value, hours_after=10):
    confirmed = ticket.gate_stamp + timedelta(hours=hours_after)
    return GateReleaseSlip(ticket.key, ticket.manifest_edition, confirmed,
                           confirmed + timedelta(hours=2), value)


def _both_slips(original, corrected, value, corrected_value=None):
    chosen = corrected_value if corrected_value is not None else value
    return (_slip(original, value), _slip(corrected, chosen))


def _run(desk, tickets, slips):
    return triage_error_orders(
        desk.berth_assessment_model, tuple(tickets), tuple(slips),
        desk.reefer_revision_window, desk.reefer_ticket_population.double_sign_review_holdout)


def _history_pair(desk, key='1701-9001', yard_bump=8.0):
    base = next(pair for pair in desk.reefer_ticket_population.double_sign_review_holdout
                if pair.reefer_ticket.key == '1701-0511').reefer_ticket
    original = replace(base, key=key, manifest_edition=1)
    corrected = replace(original, manifest_edition=2,
                        values=(original.values[0], min(80.0, original.values[1] + yard_bump), original.values[2]),
                        customs_arrival=original.customs_arrival + timedelta(hours=8))
    return original, corrected


def test_gate_missing_receipt_for_either_edition_holds(dispute_docket_desk):
    original, corrected = _history_pair(dispute_docket_desk)
    # 只有原版回执，更正版缺对应回执。
    report = _run(dispute_docket_desk, [original, corrected], [_slip(original, 90.0)])
    case = report.cases[0]
    assert case.gate == GATE_MISSING_RECEIPT and case.route == ROUTE_HOLD
    assert case.model_residual is None and case.actual is None
    assert any('missing_receipt' in item for item in case.basis)
    # 两版都缺回执同样待核。
    empty = _run(dispute_docket_desk, [original, corrected], [])
    assert empty.cases[0].gate == GATE_MISSING_RECEIPT and empty.cases[0].route == ROUTE_HOLD


def test_diverging_actuals_hold_even_when_readings_change(dispute_docket_desk):
    original, corrected = _history_pair(dispute_docket_desk, key='1701-9002')
    slips = _both_slips(original, corrected, 90.0, corrected_value=95.5)
    report = _run(dispute_docket_desk, [original, corrected], slips)
    case = report.cases[0]
    assert case.gate == GATE_ACTUALS_DIVERGE and case.route == ROUTE_HOLD
    assert case.model_residual is None
    assert case.basis == (GATE_ACTUALS_DIVERGE,)


def test_reading_dominant_correction_returns_to_source(dispute_docket_desk):
    original, corrected = _history_pair(dispute_docket_desk, key='1701-0701')
    slips = _both_slips(original, corrected, 90.17)
    report = _run(dispute_docket_desk, [original, corrected], slips)
    case = report.cases[0]
    assert case.gate is None and case.route == ROUTE_RETURN_SOURCE
    assert case.reading_impact == pytest.approx(7.0351, abs=1e-3)
    assert abs(case.model_residual) < abs(case.reading_impact)
    assert case.measured_impact > 0 and case.imputation_impact == 0
    assert all(component.measured and not component.imputation_only for component in case.components)
    assert 'reading_correction_dominant' in case.basis


def test_imputation_is_never_counted_as_measured_correction(dispute_docket_desk):
    base = next(pair for pair in dispute_docket_desk.reefer_ticket_population.double_sign_review_holdout
                if pair.reefer_ticket.key == '1701-0497').reefer_ticket
    original = replace(base, key='1701-9003', manifest_edition=1,
                       values=(base.values[0], None, base.values[2]))
    corrected = replace(original, manifest_edition=2, values=(original.values[0], 40.0, original.values[2]),
                        customs_arrival=original.customs_arrival + timedelta(hours=6))
    report = _run(dispute_docket_desk, [original, corrected], _both_slips(original, corrected, 62.066))
    case = report.cases[0]
    assert case.measured_impact == 0 and case.imputation_impact > 0
    assert all(component.imputation_only for component in case.components)
    # 没有实测更正，单票不能以读数问题退回单据源。
    assert case.route in (ROUTE_HOLD, ROUTE_RETRAIN)
    assert 'no_measured_correction' in case.basis


def test_attribution_components_sum_exactly_to_forecast_delta(dispute_docket_desk):
    original, corrected = _history_pair(dispute_docket_desk, key='1701-9004', yard_bump=6.0)
    original_forecast, corrected_forecast, components = reading_attribution(
        dispute_docket_desk.berth_assessment_model, original, corrected)
    assert sum(item.delta for item in components) == pytest.approx(corrected_forecast - original_forecast)
    assert corrected_forecast != original_forecast


def test_original_model_is_reused_without_retraining(dispute_docket_desk):
    # 原回验（backcheck）对象不被错单流程触碰。
    before = dispute_docket_desk.double_sign_review_report.serialize()
    original, corrected = _history_pair(dispute_docket_desk, key='1701-9005')
    _run(dispute_docket_desk, [original, corrected], _both_slips(original, corrected, 90.17))
    assert dispute_docket_desk.double_sign_review_report.serialize() == before
    # 原版预测与直接编码一致，证明复用同一冻结模型。
    from berthclock.error_triage.service import _forecast
    direct = _forecast(dispute_docket_desk.berth_assessment_model, original)
    report = _run(dispute_docket_desk, [original, corrected], _both_slips(original, corrected, 90.17))
    assert report.cases[0].original_forecast == pytest.approx(direct)


def test_order_permutation_keeps_every_route_identical(dispute_docket_desk):
    tickets, slips = [], []
    for index in range(6):
        original, corrected = _history_pair(dispute_docket_desk, key=f'1701-91{index:02d}', yard_bump=4.0 + index)
        tickets.extend([original, corrected])
        slips.extend(_both_slips(original, corrected, 90.17))
    forward = _run(dispute_docket_desk, tickets, slips)
    reversed_input = _run(dispute_docket_desk, list(reversed(tickets)), list(reversed(slips)))
    shuffled = _run(dispute_docket_desk, tickets[::2] + tickets[1::2], slips[1::2] + slips[::2])
    keyed = lambda report: {case.key: case.serialize() for case in report.cases}
    assert keyed(forward) == keyed(reversed_input) == keyed(shuffled)
    assert [case.key for case in forward.cases] == sorted(case.key for case in forward.cases)


def test_holdout_bias_evidence_uses_independent_window(dispute_docket_desk):
    holdout = dispute_docket_desk.reefer_ticket_population.double_sign_review_holdout
    evidence = evaluate_holdout_bias(dispute_docket_desk.berth_assessment_model, holdout)
    assert evidence.count == len(holdout)
    assert evidence.systematic is False and evidence.reason == 'no_systematic_bias'
    tiny = evaluate_holdout_bias(dispute_docket_desk.berth_assessment_model, holdout[:3])
    assert tiny.systematic is False and tiny.reason == 'holdout_too_small'


def test_systematic_bias_routes_model_residual_cases_to_retrain(dispute_docket_desk):
    # 构造带系统性正偏差的留出样本，证明复训依据来自独立留出证据而非单票。
    holdout = []
    for pair in dispute_docket_desk.reefer_ticket_population.double_sign_review_holdout[:20]:
        biased = replace(pair.gate_release_slip, value=max(1.0, pair.target - 12.0))
        holdout.append(replace(pair, gate_release_slip=biased))
    evidence = evaluate_holdout_bias(dispute_docket_desk.berth_assessment_model, holdout)
    assert evidence.systematic and evidence.reason == 'systematic_bias'

    original, corrected = _history_pair(dispute_docket_desk, key='1701-9200', yard_bump=2.0)
    slips = _both_slips(original, corrected, 90.17)
    report = triage_error_orders(
        dispute_docket_desk.berth_assessment_model, [original, corrected], slips,
        dispute_docket_desk.reefer_revision_window, holdout)
    case = report.cases[0]
    assert case.route == ROUTE_RETRAIN
    assert abs(case.model_residual) > abs(case.reading_impact)
    assert 'holdout_systematic_bias' in case.basis


def test_offsetting_tie_without_population_bias_stays_on_hold(dispute_docket_desk):
    # 选原始残差接近零的票，使读数更正与更正后残差近相抵。
    base = next(pair for pair in dispute_docket_desk.reefer_ticket_population.double_sign_review_holdout
                if pair.reefer_ticket.key == '1701-0478')
    original = replace(base.reefer_ticket, key='1701-9300', manifest_edition=1)
    corrected = replace(original, manifest_edition=2,
                        values=(original.values[0], original.values[1] + 8.0, original.values[2]),
                        customs_arrival=original.customs_arrival + timedelta(hours=6))
    report = _run(dispute_docket_desk, [original, corrected], _both_slips(original, corrected, base.target))
    case = report.cases[0]
    assert case.route == ROUTE_HOLD
    assert abs(abs(case.reading_impact) - abs(case.model_residual)) < abs(case.reading_impact) * 0.25
    assert any(item in ('offsetting_unresolved', 'near_tie_needs_review') for item in case.basis)


def test_report_exposes_reading_impact_residual_and_basis(dispute_docket_desk):
    report = dispute_docket_desk.error_triage_report().serialize()
    assert set(report['routes']) == {ROUTE_RETRAIN, ROUTE_RETURN_SOURCE, ROUTE_HOLD}
    sample = next(case for case in report['cases'] if case['key'] == '1701-0701')
    assert {'reading_impact', 'measured_impact', 'imputation_impact', 'model_residual',
            'components', 'basis', 'forecasts', 'actual'} <= set(sample)
    assert sample['route'] == ROUTE_RETURN_SOURCE and sample['actual'] == 90.17
    assert report['holdout']['count'] >= 16


def test_pair_editions_ignore_cross_phase_and_single_edition_tickets(dispute_docket_desk):
    records = dispute_docket_desk.reefer_ticket_intake.records
    pairs = _pair_editions(records)
    keys = {original.key for original, _ in pairs}
    assert '1701-0625' in keys  # 同属 current 的两版仍成对
    for original, corrected in pairs:
        assert original.work_period == corrected.work_period
        assert corrected.manifest_edition > original.manifest_edition
