"""
智能运维增强版功能测试

覆盖:
1. 诊断报告引擎（螺栓/法兰面证据与动态文本）
2. 数据漂移分级（纯函数 compute_feature_stats / classify_drift）
3. 告警复核状态机（合法/非法流转、结论推断、回流样本筛选）
4. 模型注册中心（登记/多版本/生效切换/回退，DB不可用降级到内存）
5. 端到端链路（登记模型版本 -> 预测产生高等级结果 -> 创建复核任务 ->
   提交复核结论 -> 查询诊断报告），在无数据库/无torch环境下走降级路径

说明:
- 运行环境无 MySQL，服务均走内存降级路径；无 torch 时预测走规则分支。
- 关键链路以纯计算与内存降级为主，保证可离线验证。
"""

import sys
import numpy as np
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestDiagnosisEngine:
    """诊断报告引擎测试"""

    def _service(self):
        from app.services.diagnosis_service import DiagnosisService
        return DiagnosisService()

    def test_bolt_evidence_declining(self):
        """持续衰减的螺栓应识别出均值下降/斜率/波动等依据"""
        svc = self._service()
        rng = np.random.RandomState(1)
        data = np.concatenate([
            np.full(60, 600.0) + rng.randn(60) * 3,
            np.linspace(600, 350, 40)
        ])
        ev = svc.build_bolt_evidence(data, status_code=2, confidence=0.66, risk_score=4.2)

        assert ev['data_points'] == 100
        assert ev['recent_overview']['count'] == 100
        assert ev['mean_change_24h']['delta'] < 0        # 近窗口均值下降
        assert ev['slope_change']['recent_slope'] < 0    # 斜率为负
        assert len(ev['reasons']) >= 2

    def test_bolt_summary_is_dynamic(self):
        """不同数据应生成不同文本摘要（非固定句式硬拼）"""
        svc = self._service()
        stable = np.full(100, 600.0) + np.random.RandomState(2).randn(100) * 2
        drifting = np.linspace(600, 300, 100)

        s1 = svc.render_bolt_summary(
            svc.build_bolt_evidence(stable, 0, 0.95, 9.0))
        s2 = svc.render_bolt_summary(
            svc.build_bolt_evidence(drifting, 3, 0.6, 2.0))

        assert s1 != s2
        assert '正常' in s1
        assert '紧急级预警' in s2

    def test_bolt_below_safe_range(self):
        """明显低于安全下限时应给出偏差依据"""
        svc = self._service()
        data = np.full(100, 200.0)   # 低于 min_normal=400
        ev = svc.build_bolt_evidence(data, 4, 0.9, 1.0)
        assert ev['safe_range']['side'] == 'below'
        assert ev['safe_range']['deviation'] < 0

    def test_flange_evidence_imbalance(self):
        """组内个别螺栓拖高整体时应识别不均衡与影响最大螺栓"""
        svc = self._service()
        good = [np.full(50, 600.0) + np.random.RandomState(i).randn(50) * 2
                for i in range(4)]
        bad = np.full(50, 250.0)     # 明显异常的螺栓
        multi = good + [bad]
        ev = svc.build_flange_evidence(
            multi, status_code=3, confidence=0.7, risk_score=3.0,
            bolt_ids=[f'B{i}' for i in range(5)])

        assert ev['bolt_count'] == 5
        assert ev['imbalance']['is_imbalanced'] is True
        # 影响最大的应是异常螺栓 B4
        assert ev['most_influential_bolt']['bolt_id'] == 'B4'
        assert ev['top_risky_bolts'][0]['bolt_id'] == 'B4'

    def test_flange_attention_influence(self):
        """提供注意力权重时应据此判定影响最大的螺栓"""
        svc = self._service()
        multi = [np.full(30, 600.0) for _ in range(3)]
        ev = svc.build_flange_evidence(
            multi, 2, 0.8, 5.0, bolt_ids=['A', 'B', 'C'],
            attention_weights=[0.1, 0.7, 0.2])
        assert ev['most_influential_bolt']['source'] == 'attention'
        assert ev['most_influential_bolt']['bolt_id'] == 'B'

    def test_empty_data(self):
        """空数据应安全降级"""
        svc = self._service()
        ev = svc.build_bolt_evidence(np.array([]), 0, 0.5, 5.0)
        assert ev['data_points'] == 0
        assert '无有效' in svc.render_bolt_summary(ev)


class TestDriftClassification:
    """数据漂移分级测试（纯函数）"""

    def test_feature_stats_basic(self):
        from app.services.drift_service import compute_feature_stats
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        stats = compute_feature_stats(data)
        assert stats['count'] == 5
        assert stats['mean'] == 3.0
        assert stats['p50'] == 3.0

    def test_feature_stats_missing(self):
        from app.services.drift_service import compute_feature_stats
        data = np.array([1.0, np.nan, 3.0, np.nan])
        stats = compute_feature_stats(data)
        assert stats['count'] == 2
        assert stats['missing_ratio'] > 0

    def test_no_drift(self):
        from app.services.drift_service import classify_drift
        base = {'mean': 600, 'std': 10, 'p50': 600, 'volatility': 0.017,
                'anomaly_ratio': 0.0, 'missing_ratio': 0.0}
        cur = dict(base)
        ref = {'mean': 0.2, 'std': 0.5, 'p50': 0.2, 'volatility': 0.5,
               'anomaly_ratio': 0.15, 'missing_ratio': 0.1}
        w = {'mean': 0.3, 'std': 0.2, 'p50': 0.1, 'volatility': 0.2,
             'anomaly_ratio': 0.15, 'missing_ratio': 0.05}
        lv = {'slight': 0.15, 'moderate': 0.30, 'severe': 0.50}
        res = classify_drift(cur, base, ref, w, lv)
        assert res['drift_level'] == 'none'
        assert res['drift_score'] == 0.0

    def test_severe_drift(self):
        from app.services.drift_service import classify_drift
        base = {'mean': 600, 'std': 10, 'p50': 600, 'volatility': 0.017,
                'anomaly_ratio': 0.0, 'missing_ratio': 0.0}
        cur = {'mean': 300, 'std': 60, 'p50': 300, 'volatility': 0.2,
               'anomaly_ratio': 0.3, 'missing_ratio': 0.2}
        ref = {'mean': 0.2, 'std': 0.5, 'p50': 0.2, 'volatility': 0.5,
               'anomaly_ratio': 0.15, 'missing_ratio': 0.1}
        w = {'mean': 0.3, 'std': 0.2, 'p50': 0.1, 'volatility': 0.2,
             'anomaly_ratio': 0.15, 'missing_ratio': 0.05}
        lv = {'slight': 0.15, 'moderate': 0.30, 'severe': 0.50}
        res = classify_drift(cur, base, ref, w, lv)
        assert res['drift_level'] == 'severe'
        assert res['drift_score'] >= 0.5

    def test_level_ge(self):
        from app.services.drift_service import level_ge
        assert level_ge('severe', 'moderate') is True
        assert level_ge('slight', 'moderate') is False
        assert level_ge('moderate', 'moderate') is True


class TestReviewStateMachine:
    """告警复核状态机测试"""

    def test_valid_transitions(self):
        from app.services.review_service import (
            can_transition, STATUS_PENDING, STATUS_ACKNOWLEDGED,
            STATUS_INSPECTING, STATUS_CONFIRMED_ANOMALY, STATUS_REPAIRED,
            STATUS_CLOSED
        )
        assert can_transition(STATUS_PENDING, STATUS_ACKNOWLEDGED)
        assert can_transition(STATUS_ACKNOWLEDGED, STATUS_INSPECTING)
        assert can_transition(STATUS_INSPECTING, STATUS_CONFIRMED_ANOMALY)
        assert can_transition(STATUS_CONFIRMED_ANOMALY, STATUS_REPAIRED)
        assert can_transition(STATUS_REPAIRED, STATUS_CLOSED)

    def test_invalid_transitions(self):
        from app.services.review_service import (
            can_transition, STATUS_PENDING, STATUS_REPAIRED, STATUS_CLOSED
        )
        # 待复核不能直接跳到已完成维修
        assert not can_transition(STATUS_PENDING, STATUS_REPAIRED)
        # 已关闭不能再流转
        assert not can_transition(STATUS_CLOSED, STATUS_PENDING)

    def test_infer_conclusion(self):
        from app.services.review_service import (
            infer_conclusion, STATUS_CONFIRMED_FALSE, STATUS_CONFIRMED_ANOMALY,
            CONCLUSION_FALSE_POSITIVE, CONCLUSION_TRUE_POSITIVE
        )
        assert infer_conclusion(STATUS_CONFIRMED_FALSE) == CONCLUSION_FALSE_POSITIVE
        assert infer_conclusion(STATUS_CONFIRMED_ANOMALY) == CONCLUSION_TRUE_POSITIVE

    def test_create_and_submit_review_memory(self):
        """无数据库时复核任务走内存降级，完整流转应成功"""
        from app.services.review_service import (
            ReviewService, STATUS_ACKNOWLEDGED, STATUS_INSPECTING,
            STATUS_CONFIRMED_ANOMALY
        )
        svc = ReviewService()
        task = svc.create_review_task(
            prediction_id=None, node_type='螺栓', node_id='9001',
            pw_type='检查级预警', confidence=0.66, risk_score=4.2,
            diagnosis='测试', rec_measures='加强巡检')
        assert task['id'] is not None
        assert task['status'] == 'pending_review'

        r1 = svc.submit_review(task['id'], STATUS_ACKNOWLEDGED, reviewer='张工')
        assert r1['success']
        r2 = svc.submit_review(task['id'], STATUS_INSPECTING, reviewer='张工')
        assert r2['success']
        r3 = svc.submit_review(
            task['id'], STATUS_CONFIRMED_ANOMALY, reviewer='张工',
            field_note='确认松动')
        assert r3['success']
        assert r3['task']['conclusion'] == 'true_positive'

    def test_illegal_submit_rejected(self):
        from app.services.review_service import ReviewService, STATUS_REPAIRED
        svc = ReviewService()
        task = svc.create_review_task(
            prediction_id=None, node_type='螺栓', node_id='9002',
            pw_type='紧急级预警', confidence=0.8, risk_score=2.0)
        # 待复核 -> 已完成维修 非法
        res = svc.submit_review(task['id'], STATUS_REPAIRED, reviewer='李工')
        assert not res['success']

    def test_feedback_samples(self):
        """误报结论应能被回流样本筛选出来"""
        from app.services.review_service import (
            ReviewService, STATUS_CONFIRMED_FALSE
        )
        svc = ReviewService()
        task = svc.create_review_task(
            prediction_id=None, node_type='螺栓', node_id='9003',
            pw_type='检查级预警', confidence=0.55, risk_score=5.0)
        svc.submit_review(task['id'], STATUS_CONFIRMED_FALSE, reviewer='王工')
        samples = svc.get_feedback_samples('false_positive')
        assert samples['counts']['false_positive'] >= 1


class TestModelRegistry:
    """模型注册中心测试（DB不可用时内存降级）"""

    def test_register_and_versions(self, tmp_path):
        from app.services.model_registry_service import ModelRegistryService
        # 清空类级内存存储，避免与其它用例串扰
        ModelRegistryService._memory_store = {}

        # 造一个假模型文件
        model_file = tmp_path / "bolt_lstm_test1.pt"
        model_file.write_bytes(b"dummy-model-bytes")

        svc = ModelRegistryService()
        rec1 = svc.register_version(
            model_type='bolt', node_id='test1', model_file=str(model_file),
            metrics={'val_acc': 0.9}, sample_count=500,
            baseline_stats={'mean': 600})
        assert rec1['status'] == 'active'

        # 第二个版本
        model_file2 = tmp_path / "bolt_lstm_test1_v2.pt"
        model_file2.write_bytes(b"dummy-model-bytes-2")
        rec2 = svc.register_version(
            model_type='bolt', node_id='test1', model_file=str(model_file2),
            metrics={'val_acc': 0.95}, sample_count=800)

        versions = svc.get_all_versions('bolt', 'test1')
        assert len(versions) >= 2

        active = svc.get_active_version('bolt', 'test1')
        assert active is not None
        assert active['status'] == 'active'

    def test_rollback_active_version(self, tmp_path):
        from app.services.model_registry_service import ModelRegistryService
        ModelRegistryService._memory_store = {}

        f1 = tmp_path / "bolt_lstm_test2.pt"
        f1.write_bytes(b"v1")
        f2 = tmp_path / "bolt_lstm_test2_b.pt"
        f2.write_bytes(b"v2")

        svc = ModelRegistryService()
        r1 = svc.register_version('bolt', 'test2', str(f1),
                                  metrics={'val_acc': 0.9})
        r2 = svc.register_version('bolt', 'test2', str(f2),
                                  metrics={'val_acc': 0.8})

        # 回退到第一个版本
        result = svc.set_active_version('bolt', 'test2', r1['version'],
                                        restore_file=False)
        assert result is not None
        assert result['version'] == r1['version']
        assert result['status'] == 'active'

        active = svc.get_active_version('bolt', 'test2')
        assert active['version'] == r1['version']


class TestEndToEnd:
    """端到端链路：预测(高等级) -> 复核任务 -> 提交结论 -> 诊断报告"""

    def test_full_chain_memory(self):
        from app.services.diagnosis_service import DiagnosisService
        from app.services.review_service import (
            ReviewService, STATUS_ACKNOWLEDGED, STATUS_INSPECTING,
            STATUS_CONFIRMED_ANOMALY, STATUS_REPAIRED, STATUS_CLOSED
        )

        # 1) 构造一个明显低于安全下限的螺栓（应判为高等级）
        data = np.full(100, 250.0) + np.random.RandomState(3).randn(100) * 5
        status_code = 3  # 紧急级预警（模拟规则/模型输出）
        confidence = 0.66
        risk_score = 2.0

        # 2) 诊断报告
        diag = DiagnosisService()
        report = diag.diagnose_bolt(
            node_id='7001', data=data, status_code=status_code,
            confidence=confidence, risk_score=risk_score, save_to_db=False)
        assert report['status'] == '紧急级预警'
        assert report['evidence']['safe_range']['side'] == 'below'
        assert len(report['summary_text']) > 10

        # 3) 高等级 -> 创建复核任务
        review = ReviewService()
        assert review.should_create_review(status_code)
        task = review.create_review_task(
            prediction_id=None, node_type='螺栓', node_id='7001',
            pw_type='紧急级预警', confidence=confidence, risk_score=risk_score,
            diagnosis=report['summary_text'])

        # 4) 走完整闭环
        for target in (STATUS_ACKNOWLEDGED, STATUS_INSPECTING,
                       STATUS_CONFIRMED_ANOMALY, STATUS_REPAIRED, STATUS_CLOSED):
            res = review.submit_review(task['id'], target, reviewer='测试员')
            assert res['success'], res['message']

        # 5) 结论应为真异常
        final = review.list_tasks(limit=100)
        matched = [t for t in final if t['id'] == task['id']]
        assert matched and matched[0]['conclusion'] == 'true_positive'
        assert matched[0]['status'] == 'closed'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
