"""
漏报回溯 + 分段分布输出漂移 + 决策引擎 测试

分三部分:
1. 纯函数单测（无需 DB / torch）:
   - 漏报回溯: replay_should_alarm / detect_escalation / summarize_backtrack
   - 输出分布: compute_output_distribution / compare_distributions
   - 决策引擎: decide_action 四种动作(retrain/rollback/adjust_threshold/none)
2. 漏报回溯 DB 集成（内存 sqlite）:
   - 正常预测 + 后验窗口内后续升级/复核确认/状态回放 -> 识别为漏报并建重训任务
3. 分段输出分布 DB 集成:
   - 造出历史(平稳高置信) vs 当前(低置信/高风险偏移)的预测记录，
     分段对比应判为“明显变化”，决策引擎据 FP/FN 主导给出动作

说明: 漏报回溯服务与漂移服务不依赖 torch，可在无重型依赖环境直接运行。
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ==================== Part 1: 纯函数 ====================

class TestFalseNegativePureFns:
    def test_replay_should_alarm(self):
        from app.services.false_negative_service import replay_should_alarm
        assert replay_should_alarm(np.full(20, 250.0), 400, 800, 2)['should_alarm'] is True
        assert replay_should_alarm(np.full(20, 600.0), 400, 800, 2)['should_alarm'] is False
        # 空数据安全
        assert replay_should_alarm(np.array([]), 400, 800, 2)['should_alarm'] is False

    def test_detect_escalation(self):
        from app.services.false_negative_service import detect_escalation
        assert detect_escalation([0, 1, 2], 2)['escalated'] is True
        assert detect_escalation([0, 1, 1], 2)['escalated'] is False
        assert detect_escalation([], 2)['escalated'] is False

    def test_summarize_backtrack(self):
        from app.services.false_negative_service import summarize_backtrack
        cands = [
            {'is_false_negative': True, 'evidence_sources': ['review', 'replay']},
            {'is_false_negative': True, 'evidence_sources': ['followup']},
            {'is_false_negative': False, 'evidence_sources': []},
        ]
        s = summarize_backtrack(cands)
        assert s['total_candidates'] == 3
        assert s['false_negative_count'] == 2
        assert s['by_source']['review'] == 1
        assert s['by_source']['followup'] == 1


class TestOutputDistributionPureFns:
    def test_compute_distribution(self):
        from app.services.drift_service import compute_output_distribution
        recs = [
            {'pw_type': '正常', 'confidence': 0.9, 'risk_score': 8.0, 'conclusion': 'true_positive'},
            {'pw_type': '检查级预警', 'confidence': 0.5, 'risk_score': 3.0, 'conclusion': 'false_positive'},
            {'pw_type': '正常', 'confidence': 0.85, 'risk_score': 7.5, 'conclusion': None},
        ]
        d = compute_output_distribution(recs, [0.1, 0.5, 0.9], [0.0, 0.6, 0.8, 1.0])
        assert d['total'] == 3
        assert 0.0 <= d['high_level_ratio'] <= 1.0
        assert '0.5' in d['risk_quantiles']
        assert set(d['confidence_strata'].keys()) <= {'low', 'mid', 'high'}
        # 1 fp / (1 fp + 1 tp) = 0.5
        assert d['false_positive_rate'] == 0.5

    def test_compare_distributions_changed(self):
        from app.services.drift_service import compute_output_distribution, compare_distributions
        base = [{'pw_type': '正常', 'confidence': 0.9, 'risk_score': 8.0,
                 'conclusion': 'true_positive'} for _ in range(20)]
        cur = [{'pw_type': '检查级预警', 'confidence': 0.55, 'risk_score': 3.0,
                'conclusion': 'false_positive'} for _ in range(20)]
        th = {'risk_quantile_shift': 1.5, 'distribution_distance': 0.25,
              'high_level_ratio_delta': 0.15, 'false_positive_rate_delta': 0.15,
              'false_negative_rate_delta': 0.10}
        b = compute_output_distribution(base, [0.1, 0.5, 0.9], [0, 0.6, 0.8, 1.0])
        c = compute_output_distribution(cur, [0.1, 0.5, 0.9], [0, 0.6, 0.8, 1.0])
        cmp = compare_distributions(c, b, th)
        assert cmp['changed'] is True
        assert cmp['metrics']['risk_quantile_shift'] >= 1.5

    def test_compare_distributions_stable(self):
        from app.services.drift_service import compute_output_distribution, compare_distributions
        recs = [{'pw_type': '正常', 'confidence': 0.9, 'risk_score': 8.0,
                 'conclusion': 'true_positive'} for _ in range(20)]
        th = {'risk_quantile_shift': 1.5, 'distribution_distance': 0.25,
              'high_level_ratio_delta': 0.15, 'false_positive_rate_delta': 0.15,
              'false_negative_rate_delta': 0.10}
        d = compute_output_distribution(recs, [0.1, 0.5, 0.9], [0, 0.6, 0.8, 1.0])
        cmp = compare_distributions(d, d, th)
        assert cmp['changed'] is False


class TestDecisionEngine:
    POLICY = {'retrain_input_level': 'moderate', 'metric_regression_gap': 0.05,
              'fp_dominant_gap': 0.10, 'fn_dominant_gap': 0.05}

    def test_rollback(self):
        from app.services.drift_service import decide_action
        r = decide_action('none', {'changed': False, 'signals': []},
                          0.0, 0.0, 0.08, self.POLICY)
        assert r['recommended_action'] == 'rollback'

    def test_retrain_on_input_drift(self):
        from app.services.drift_service import decide_action
        r = decide_action('severe', {'changed': True, 'signals': ['x']},
                          None, None, None, self.POLICY)
        assert r['recommended_action'] == 'retrain'

    def test_retrain_on_fn_dominant(self):
        from app.services.drift_service import decide_action
        r = decide_action('none', {'changed': True, 'signals': ['x']},
                          0.02, 0.12, None, self.POLICY)
        assert r['recommended_action'] == 'retrain'

    def test_adjust_threshold_on_fp_dominant(self):
        from app.services.drift_service import decide_action
        r = decide_action('none', {'changed': True, 'signals': ['x']},
                          0.20, 0.0, None, self.POLICY)
        assert r['recommended_action'] == 'adjust_threshold'

    def test_adjust_threshold_output_only(self):
        from app.services.drift_service import decide_action
        r = decide_action('slight', {'changed': True, 'signals': ['x']},
                          None, None, None, self.POLICY)
        assert r['recommended_action'] == 'adjust_threshold'

    def test_none(self):
        from app.services.drift_service import decide_action
        r = decide_action('none', {'changed': False, 'signals': []},
                          None, None, None, self.POLICY)
        assert r['recommended_action'] == 'none'


# ==================== DB 集成夹具 ====================

def _bind_memory_db():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool
    from app.utils.database import db_manager, Base
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    db_manager._engine = engine
    db_manager._session_factory = sessionmaker(bind=engine)
    db_manager._is_connected = True
    return engine


def _unbind_db():
    from app.utils.database import db_manager
    db_manager._engine = None
    db_manager._session_factory = None
    db_manager._is_connected = False


@pytest.fixture(autouse=True)
def _reset_review_memory():
    from app.services.review_service import ReviewService
    ReviewService._memory_tasks = []
    ReviewService._memory_retrain = []
    ReviewService._memory_seq = {'task': 0, 'retrain': 0}
    yield


def _add_prediction(engine, node_id, pw_type, conf, risk, when,
                    node_type='螺栓', bolt=True):
    from sqlalchemy.orm import sessionmaker
    from app.utils.database import AbnormalPrediction
    S = sessionmaker(bind=engine)()
    try:
        p = AbnormalPrediction(
            bolt_id=int(node_id) if bolt else None,
            flm_id=None if bolt else node_id,
            node_type=node_type, year_month=when.strftime('%Y%m'),
            pw_type=pw_type, confidence=conf, risk_score=risk,
            create_time=when)
        S.add(p); S.commit(); pid = p.id
    finally:
        S.close()
    return pid


def _add_bolt_data(engine, sensor_id, values, start):
    from sqlalchemy.orm import sessionmaker
    from app.utils.database import BoltData
    S = sessionmaker(bind=engine)()
    try:
        for i, v in enumerate(values):
            S.add(BoltData(sensor_id=sensor_id, collector_id=123, splitter_num=456,
                           position='A面', ptf=float(v),
                           create_time=start + timedelta(minutes=i)))
        S.commit()
    finally:
        S.close()


# ==================== Part 2: 漏报回溯 DB 集成 ====================

class TestFalseNegativeBacktrackIntegration:

    def test_backtrack_detects_fn_by_followup_and_replay(self):
        engine = _bind_memory_db()
        try:
            from app.services.false_negative_service import FalseNegativeService
            from app.services.review_service import ReviewService

            node = '4101'
            t0 = datetime.now() - timedelta(days=10)
            # 候选：一条“正常”预测（当时没报）
            _add_prediction(engine, node, '正常', 0.9, 8.0, t0)
            # 后续预测升级为检查级（证实有问题）
            _add_prediction(engine, node, '检查级预警', 0.7, 3.0, t0 + timedelta(days=2))
            # 后验窗口内真实数据明显偏低（状态回放应判需报警）
            _add_bolt_data(engine, int(node), np.full(60, 250.0),
                           t0 + timedelta(days=1))

            svc = FalseNegativeService()
            res = svc.backtrack_node('螺栓', node)

            assert res['summary']['false_negative_count'] >= 1
            fn = res['false_negatives'][0]
            assert fn['is_false_negative'] is True
            # followup 与 replay 两路证据都应命中
            assert 'followup' in fn['evidence_sources']
            assert 'replay' in fn['evidence_sources']
            assert res['need_retrain'] is True

            # 应创建了 reason=false_negative 的重训任务，且带推荐动作 retrain
            tasks = ReviewService().list_retrain_tasks()
            fn_tasks = [t for t in tasks if t['reason'] == 'false_negative']
            assert len(fn_tasks) >= 1
            assert fn_tasks[0]['detail'].get('recommended_action') == 'retrain'
        finally:
            _unbind_db()

    def test_backtrack_no_fn_when_stable(self):
        engine = _bind_memory_db()
        try:
            from app.services.false_negative_service import FalseNegativeService
            node = '4102'
            t0 = datetime.now() - timedelta(days=10)
            _add_prediction(engine, node, '正常', 0.95, 9.0, t0)
            # 后续仍正常 + 数据平稳，无任何升级证据
            _add_prediction(engine, node, '正常', 0.93, 8.8, t0 + timedelta(days=2))
            _add_bolt_data(engine, int(node), np.full(60, 600.0),
                           t0 + timedelta(days=1))

            res = FalseNegativeService().backtrack_node('螺栓', node)
            assert res['summary']['false_negative_count'] == 0
            assert res['need_retrain'] is False
        finally:
            _unbind_db()

    def test_backtrack_detects_fn_by_review_record(self):
        engine = _bind_memory_db()
        try:
            from app.services.false_negative_service import FalseNegativeService
            from app.services.review_service import (
                ReviewService, STATUS_ACKNOWLEDGED, STATUS_INSPECTING,
                STATUS_CONFIRMED_ANOMALY,
            )
            node = '4103'
            t0 = datetime.now() - timedelta(days=10)
            _add_prediction(engine, node, '关注级预警', 0.6, 6.0, t0)
            # 后验窗口内出现一条被确认异常的复核记录（来自其它高等级预测）
            rev = ReviewService().create_review_task(
                prediction_id=None, node_type='螺栓', node_id=node,
                pw_type='检查级预警', confidence=0.7, risk_score=3.0)
            for tgt in (STATUS_ACKNOWLEDGED, STATUS_INSPECTING, STATUS_CONFIRMED_ANOMALY):
                ReviewService().submit_review(rev['id'], tgt, reviewer='测试')
            # 平稳数据，确保 followup/replay 不触发，只靠 review 证据
            _add_bolt_data(engine, int(node), np.full(30, 600.0),
                           t0 + timedelta(days=1))

            res = FalseNegativeService().backtrack_node('螺栓', node)
            fns = res['false_negatives']
            assert any('review' in f['evidence_sources'] for f in fns)
        finally:
            _unbind_db()


# ==================== Part 3: 分段输出分布 DB 集成 ====================

class TestSegmentedOutputDrift:

    def test_segmented_output_drift_detects_shift(self):
        engine = _bind_memory_db()
        try:
            from app.services.drift_service import DriftService
            node = '4201'
            now = datetime.now()
            # 历史基准（8~30天前）：高置信、低风险分、真异常为主
            for i in range(20):
                _add_prediction(engine, node, '正常', 0.9, 8.0,
                                now - timedelta(days=12 + i % 15))
            # 当前窗口（近7天）：低置信、高风险偏移、误报为主
            for i in range(20):
                _add_prediction(engine, node, '检查级预警', 0.55, 3.0,
                                now - timedelta(days=1, hours=i))

            svc = DriftService()
            od = svc.analyze_output_drift_segmented('螺栓', node)
            assert od['available'] is True
            assert od['changed'] is True
            assert len(od['signals']) >= 1
            # 至少 node 维度有分段结果
            assert 'node' in od['segments']
        finally:
            _unbind_db()

    def test_analyze_node_embeds_decision_and_segments(self):
        engine = _bind_memory_db()
        try:
            from app.services.drift_service import DriftService
            from app.services.review_service import ReviewService
            node = '4202'
            now = datetime.now()
            for i in range(20):
                _add_prediction(engine, node, '正常', 0.9, 8.0,
                                now - timedelta(days=12 + i % 15))
            for i in range(20):
                _add_prediction(engine, node, '检查级预警', 0.55, 3.0,
                                now - timedelta(days=1, hours=i))
            # 有预紧力数据，避免输入漂移分支报错
            _add_bolt_data(engine, int(node), np.full(60, 600.0),
                           now - timedelta(days=2))

            svc = DriftService()
            res = svc.analyze_node('螺栓', node)
            assert 'decision' in res
            assert res['decision']['recommended_action'] in (
                'retrain', 'rollback', 'adjust_threshold', 'none')
            assert res['need_retrain'] is True
            # 重训任务应带上决策与证据
            tasks = ReviewService().list_retrain_tasks()
            drift_tasks = [t for t in tasks if t['reason'] == 'drift']
            assert len(drift_tasks) >= 1
            assert 'recommended_action' in drift_tasks[0]['detail']
        finally:
            _unbind_db()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
