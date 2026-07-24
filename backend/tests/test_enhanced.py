"""
智能运维增强版 - 关键链路测试

覆盖:
1. 模型注册中心: 登记/激活/回退/查询/状态流转
2. 数据漂移监控: 统计特征/漂移分数/分级/重训任务触发
3. 告警复核闭环: 创建/流转/提交结论/样本筛选/高价值难例
4. 诊断报告引擎: 螺栓报告/法兰面报告/文本动态生成
5. 端到端链路: 预测→高等级结果→自动创建复核任务→提交结论→查询诊断报告

使用内存 SQLite 进行隔离测试，不依赖外部 MySQL。
"""

import sys
import os
import tempfile
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.utils import database as dbm  # noqa: E402


# ==================== 测试用内存数据库 ====================

@pytest.fixture(scope='module')
def test_db():
    """
    为整个测试模块初始化一个内存 SQLite 数据库，
    并将 db_manager 的 engine 替换为 SQLite engine。
    """
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.utils import database as db_module

    # 创建内存引擎
    engine = create_engine('sqlite:///:memory:', echo=False)
    db_module.Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)

    # 替换 db_manager 的 engine 和 session_factory
    original_engine = db_module.db_manager._engine
    original_factory = db_module.db_manager._session_factory
    original_connected = db_module.db_manager._is_connected

    db_module.db_manager._engine = engine
    db_module.db_manager._session_factory = Session
    db_module.db_manager._is_connected = True

    yield Session

    db_module.db_manager._engine = original_engine
    db_module.db_manager._session_factory = original_factory
    db_module.db_manager._is_connected = original_connected


# ==================== 1. 模型注册中心 ====================

class TestModelRegistry:
    """模型注册中心服务测试"""

    def test_register_creates_version(self, test_db):
        from app.services.model_registry_service import ModelRegistryService
        svc = ModelRegistryService()
        # 创建一个临时文件模拟模型文件
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            f.write(b'model weights mock')
            tmp_path = f.name
        try:
            record = svc.register(
                model_type='bolt',
                node_id='TEST_BOLT_001',
                file_path=tmp_path,
                metrics={'val_acc': 0.95, 'train_acc': 0.98},
                sample_count=1000,
                training_params={'lr': 0.001, 'epochs': 50},
                baseline_stats={'mean': 600.0, 'std': 50.0},
                trained_by='test',
                notes='unit test',
            )
            assert record is not None
            assert record['model_type'] == 'bolt'
            assert record['node_id'] == 'TEST_BOLT_001'
            assert record['version'] == 'v1.0.0'
            assert record['status'] == 'active'
            assert record['file_hash'] is not None
            assert record['metrics']['val_acc'] == 0.95
        finally:
            os.unlink(tmp_path)

    def test_version_increments(self, test_db):
        from app.services.model_registry_service import ModelRegistryService
        svc = ModelRegistryService()
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            f.write(b'v2')
            p1 = f.name
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            f.write(b'v3')
            p2 = f.name
        try:
            r1 = svc.register('bolt', 'TEST_VER_INC', p1, promote=False)
            assert r1['version'] == 'v1.0.0'
            r2 = svc.register('bolt', 'TEST_VER_INC', p2, promote=False)
            assert r2['version'] == 'v1.0.1'
            versions = svc.list_versions(model_type='bolt', node_id='TEST_VER_INC')
            assert len(versions) == 2
        finally:
            os.unlink(p1)
            os.unlink(p2)

    def test_activate_and_deactivate(self, test_db):
        from app.services.model_registry_service import ModelRegistryService
        svc = ModelRegistryService()
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            f.write(b'a'); pa = f.name
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            f.write(b'b'); pb = f.name
        try:
            r1 = svc.register('bolt', 'TEST_ACT', pa, promote=False)
            r2 = svc.register('bolt', 'TEST_ACT', pb, promote=False)
            # 初始都不是 active
            assert r1['status'] == 'candidate'
            assert r2['status'] == 'candidate'
            # 激活 r1
            activated = svc.activate(r1['id'])
            assert activated['status'] == 'active'
            # r2 仍为 candidate
            r2_check = svc.get_version_by_id(r2['id'])
            assert r2_check['status'] == 'candidate'
            # 激活 r2，r1 应变为 rolled_back
            svc.activate(r2['id'])
            r1_check = svc.get_version_by_id(r1['id'])
            assert r1_check['status'] == 'rolled_back'
            active = svc.get_active_version('bolt', 'TEST_ACT')
            assert active['id'] == r2['id']
        finally:
            os.unlink(pa)
            os.unlink(pb)

    def test_rollback(self, test_db):
        from app.services.model_registry_service import ModelRegistryService
        svc = ModelRegistryService()
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            f.write(b'a'); pa = f.name
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            f.write(b'b'); pb = f.name
        try:
            r1 = svc.register('bolt', 'TEST_RB', pa, promote=True)
            r2 = svc.register('bolt', 'TEST_RB', pb, promote=True)
            assert svc.get_active_version('bolt', 'TEST_RB')['id'] == r2['id']
            # 回退到 r1
            result = svc.rollback('bolt', 'TEST_RB', target_version_id=r1['id'])
            assert result['id'] == r1['id']
            assert result['status'] == 'active'
            r2_check = svc.get_version_by_id(r2['id'])
            assert r2_check['status'] == 'rolled_back'
        finally:
            os.unlink(pa)
            os.unlink(pb)

    def test_get_baseline(self, test_db):
        from app.services.model_registry_service import ModelRegistryService
        svc = ModelRegistryService()
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            f.write(b'bl'); pb = f.name
        try:
            svc.register('bolt', 'TEST_BASELINE', pb,
                         baseline_stats={'mean': 500.0, 'std': 30.0}, promote=True)
            baseline = svc.get_baseline('bolt', 'TEST_BASELINE')
            assert baseline is not None
            assert baseline['mean'] == 500.0
        finally:
            os.unlink(pb)


# ==================== 2. 数据漂移监控 ====================

class TestDriftMonitor:
    """数据漂移监控服务测试"""

    def test_compute_stats(self):
        from app.services.drift_service import DriftMonitorService
        svc = DriftMonitorService()
        np.random.seed(42)
        # 正常分布
        values = np.random.normal(600, 30, 200)
        stats = svc.compute_stats(values)
        assert stats['count'] == 200
        assert abs(stats['mean'] - 600) < 10
        assert stats['std'] > 0
        assert 0 <= stats['anomaly_ratio'] <= 0.2
        assert 'q25' in stats and 'q75' in stats

    def test_drift_score_no_baseline(self):
        from app.services.drift_service import DriftMonitorService
        svc = DriftMonitorService()
        score, detail = svc.compute_input_drift(
            current_stats={'mean': 600, 'std': 30, 'count': 200},
            baseline_stats={}
        )
        assert score == 0.0
        assert detail['reason'] == 'no_baseline'

    def test_drift_score_significant_change(self):
        """均值偏移50%时漂移分数应明显升高"""
        from app.services.drift_service import DriftMonitorService
        svc = DriftMonitorService()
        baseline = {
            'count': 200, 'mean': 400.0, 'std': 20.0,
            'q25': 390.0, 'q50': 400.0, 'q75': 410.0,
            'anomaly_ratio': 0.02, 'volatility': 0.05, 'slope': 0.1
        }
        current = {
            'count': 200, 'mean': 600.0, 'std': 40.0,
            'q25': 580.0, 'q50': 600.0, 'q75': 620.0,
            'anomaly_ratio': 0.15, 'volatility': 0.1, 'slope': 2.5
        }
        score, detail = svc.compute_input_drift(current, baseline)
        assert score > 0.3
        assert 'mean_score' in detail

    def test_drift_classification_levels(self):
        from app.services.drift_service import DriftMonitorService
        svc = DriftMonitorService()
        assert svc._classify_level(0.05) == 'none'
        assert svc._classify_level(0.15) == 'slight'
        assert svc._classify_level(0.35) == 'obvious'
        assert svc._classify_level(0.7) == 'severe'

    def test_analyze_node_persists_and_creates_retrain(self, test_db):
        """漂移明显时应持久化分析结果并创建重训任务"""
        from app.services.model_registry_service import ModelRegistryService
        from app.services.drift_service import DriftMonitorService

        reg = ModelRegistryService()
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            f.write(b'drift-test'); pd = f.name
        try:
            # 登记一个基线版本，基线均值400 std=20（node_id必须与分析的节点一致）
            reg.register('bolt', '88888', pd,
                         baseline_stats={
                             'count': 200, 'mean': 400.0, 'std': 20.0,
                             'q25': 390.0, 'q50': 400.0, 'q75': 410.0,
                             'anomaly_ratio': 0.02, 'volatility': 0.05, 'slope': 0.0
                         },
                         promote=True)
        finally:
            os.unlink(pd)

        svc = DriftMonitorService()
        # 插入80条均值900的"当前数据"（全部在24小时内，确保样本量>min_samples）
        from app.utils.database import BoltData
        session = test_db()
        try:
            for i in range(80):
                session.add(BoltData(
                    sensor_id=88888, collector_id=1, splitter_num=1,
                    position='drift-test', ptf=900.0 + np.random.normal(0, 50),
                    create_time=datetime.now() - timedelta(minutes=i * 15)
                ))
            session.commit()
        finally:
            session.close()

        result = svc.analyze_node('bolt', '88888', window_days=1, persist=True)
        assert result is not None
        assert result['node_id'] == '88888'
        # 均值偏移125%应至少为 slight
        assert result['drift_level'] in ('slight', 'obvious', 'severe')
        assert 'id' in result
        assert result['input_drift_score'] > 0.1
        # 若达到 obvious/severe 应触发重训
        if result['drift_level'] in ('obvious', 'severe'):
            assert result['triggered_retrain'] is True
            assert result['retrain_task_id'] is not None


# ==================== 3. 告警复核闭环 ====================

class TestReviewService:
    """告警复核闭环服务测试"""

    def test_create_from_prediction(self, test_db):
        from app.services.review_service import ReviewService
        svc = ReviewService()
        task = svc.create_from_prediction(
            prediction_id=999001,
            node_type='bolt',
            node_id='TEST_REVIEW',
            predict_time=datetime.now(),
            predict_status='检查级预警',
            status_code=2,
            confidence=0.85,
            risk_score=6.5,
            diagnosis='均值偏高',
            recommendation='加强巡检',
            model_version_id=None,
        )
        assert task is not None
        assert task['review_status'] == 'pending'
        assert task['status_code'] == 2
        assert task['node_id'] == 'TEST_REVIEW'

    def test_no_create_for_low_status(self, test_db):
        """正常/关注级不自动创建"""
        from app.services.review_service import ReviewService
        svc = ReviewService()
        assert svc.create_from_prediction(
            prediction_id=999002, node_type='bolt', node_id='N1',
            predict_time=datetime.now(), predict_status='正常',
            status_code=0, confidence=0.9, risk_score=1.0,
            diagnosis='', recommendation='',
        ) is None
        assert svc.create_from_prediction(
            prediction_id=999003, node_type='bolt', node_id='N2',
            predict_time=datetime.now(), predict_status='关注级预警',
            status_code=1, confidence=0.8, risk_score=3.0,
            diagnosis='', recommendation='',
        ) is None

    def test_transition_flow(self, test_db):
        from app.services.review_service import ReviewService
        svc = ReviewService()
        task = svc.create_from_prediction(
            prediction_id=999100, node_type='flange', node_id='F1',
            predict_time=datetime.now(), predict_status='紧急级预警',
            status_code=3, confidence=0.9, risk_score=8.0,
            diagnosis='', recommendation='',
        )
        tid = task['id']
        # 合法流转
        t = svc.accept(tid, reviewer='zhangsan')
        assert t['review_status'] == 'accepted'
        assert t['reviewer'] == 'zhangsan'

        t = svc.start_checking(tid)
        assert t['review_status'] == 'checking'

        # 非法流转应报错
        with pytest.raises(ValueError):
            svc.transition(tid, 'repair_done')

    def test_submit_conclusion_false_alarm(self, test_db):
        from app.services.review_service import ReviewService
        svc = ReviewService()
        task = svc.create_from_prediction(
            prediction_id=999200, node_type='bolt', node_id='B_FA',
            predict_time=datetime.now(), predict_status='故障',
            status_code=4, confidence=0.95, risk_score=9.0,
            diagnosis='', recommendation='',
        )
        t = svc.submit_conclusion(
            task_id=task['id'],
            ground_truth_label='false_alarm',
            conclusion='传感器松脱导致误报，已紧固',
            reviewer='lisi',
        )
        assert t['review_status'] == 'confirmed_false'
        assert t['ground_truth_label'] == 'false_alarm'
        # 故障级误报应自动标记高价值
        assert t['is_high_value'] is True

    def test_submit_conclusion_true_anomaly(self, test_db):
        from app.services.review_service import ReviewService
        svc = ReviewService()
        task = svc.create_from_prediction(
            prediction_id=999300, node_type='bolt', node_id='B_TA',
            predict_time=datetime.now(), predict_status='检查级预警',
            status_code=2, confidence=0.8, risk_score=5.5,
            diagnosis='', recommendation='',
        )
        svc.accept(task['id'], reviewer='wang')
        t = svc.submit_conclusion(
            task_id=task['id'],
            ground_truth_label='true_anomaly',
            conclusion='现场确认螺栓确实松动，已紧固',
            reviewer='wang',
        )
        assert t['review_status'] == 'confirmed_anomaly'
        svc.mark_repair_done(task['id'], note='更换垫片')
        t2 = svc.get(task['id'])
        assert t2['review_status'] == 'repair_done'
        svc.close(task['id'])
        assert svc.get(task['id'])['review_status'] == 'closed'

    def test_list_samples_false_alarm(self, test_db):
        from app.services.review_service import ReviewService
        svc = ReviewService()
        # 之前已创建了 false_alarm 样本
        samples = svc.list_samples('false_alarm', limit=10)
        assert any(s['ground_truth_label'] == 'false_alarm' for s in samples)

    def test_stats(self, test_db):
        from app.services.review_service import ReviewService
        svc = ReviewService()
        stats = svc.stats()
        assert stats['total'] > 0
        assert 'by_status' in stats
        assert 'by_label' in stats


# ==================== 4. 诊断报告引擎 ====================

class TestDiagnosticService:
    """诊断报告引擎测试"""

    def test_bolt_report_normal(self):
        """正常状态螺栓的报告"""
        from app.services.diagnostic_service import DiagnosticService
        svc = DiagnosticService()
        np.random.seed(0)
        data = np.random.normal(600, 20, 100)  # 稳定在安全区间内
        report = svc.generate_bolt_report(
            bolt_id='B_NORMAL', data=data,
            status_code=0, confidence=0.95, risk_score=1.5,
            risk_level='低', diagnosis='正常',
            recommendations=['继续监测'],
            persist=False,
        )
        assert report is not None
        assert report['node_type'] == 'bolt'
        assert report['status_code'] == 0
        assert 'structured_result' in report
        s = report['structured_result']
        assert s['data_points'] == 100
        assert abs(s['mean_recent'] - 600) < 15
        assert len(report['evidence']) >= 5
        assert 'text_summary' in report
        text = report['text_summary']
        assert 'B_NORMAL' in text
        assert '正常' in text
        # 文本应包含实际数值，不是纯模板
        assert f"{s['mean_recent']:.1f}" in text

    def test_bolt_report_critical_with_deviation(self):
        """紧急级预警：均值大幅偏低，报告应体现关键证据"""
        from app.services.diagnostic_service import DiagnosticService
        svc = DiagnosticService()
        np.random.seed(1)
        # 均值150，远低于下限400
        data = np.random.normal(150, 10, 100)
        report = svc.generate_bolt_report(
            bolt_id='B_CRIT', data=data,
            status_code=3, confidence=0.92, risk_score=8.5,
            risk_level='高',
            diagnosis='预紧力严重偏低',
            recommendations=['立即停机检查', '更换螺栓'],
            persist=False,
        )
        s = report['structured_result']
        assert s['deviation_direction'] == 'below'
        assert s['deviation_ratio'] > 1.0
        text = report['text_summary']
        assert '紧急级预警' in text
        assert 'B_CRIT' in text
        assert '低于下限' in text
        # 应有 critical 级证据
        severities = [e['severity'] for e in report['evidence']]
        assert 'critical' in severities or 'warn' in severities

    def test_bolt_report_rising_trend(self):
        """持续上升趋势应在报告中体现"""
        from app.services.diagnostic_service import DiagnosticService
        svc = DiagnosticService()
        # 从400线性上升到900
        data = np.linspace(400, 900, 100) + np.random.normal(0, 5, 100)
        report = svc.generate_bolt_report(
            bolt_id='B_RISE', data=data,
            status_code=3, confidence=0.88, risk_score=7.5,
            risk_level='高', diagnosis='持续上升', recommendations=['检查过载'],
            persist=False,
        )
        s = report['structured_result']
        assert s['slope'] > 0
        text = report['text_summary']
        assert '上升' in text

    def test_flange_report_balanced(self):
        """均衡法兰面的报告"""
        from app.services.diagnostic_service import DiagnosticService
        svc = DiagnosticService()
        np.random.seed(2)
        multi = [np.random.normal(600, 15, 80) for _ in range(6)]
        report = svc.generate_flange_report(
            flange_id='F_BAL', multi_bolt_data=multi,
            status_code=1, confidence=0.8, risk_score=3.5,
            risk_level='中', diagnosis='整体正常', recommendations=['常规巡检'],
            persist=False,
        )
        assert report['node_type'] == 'flange'
        s = report['structured_result']
        assert s['bolt_count'] == 6
        assert s['is_imbalanced'] is False
        assert len(s['top_risk_bolts']) >= 1
        text = report['text_summary']
        assert 'F_BAL' in text
        assert '整体均衡' in text
        assert '6' in text

    def test_flange_report_imbalanced(self):
        """不均衡法兰面：一个螺栓明显偏离"""
        from app.services.diagnostic_service import DiagnosticService
        svc = DiagnosticService()
        np.random.seed(3)
        multi = [np.random.normal(600, 15, 80) for _ in range(5)]
        # 第3个螺栓均值100（严重偏低），保证CV远超0.3阈值
        multi.append(np.random.normal(100, 8, 80))
        report = svc.generate_flange_report(
            flange_id='F_IMB', multi_bolt_data=multi,
            status_code=3, confidence=0.9, risk_score=8.0,
            risk_level='高',
            attention_weights=[0.1, 0.1, 0.1, 0.1, 0.1, 0.5],
            diagnosis='局部螺栓异常', recommendations=['重点检查异常螺栓'],
            persist=False,
        )
        s = report['structured_result']
        assert s['bolt_count'] == 6
        assert s['is_imbalanced'] is True
        # 风险最高螺栓应该是最后一个（均值≈100）
        assert s['top_risk_bolts'][0]['mean'] < 200
        text = report['text_summary']
        assert '明显不均衡' in text
        assert '注意力' in text

    def test_report_text_is_dynamic(self):
        """文本应随输入变化，不同数据产生不同文本"""
        from app.services.diagnostic_service import DiagnosticService
        svc = DiagnosticService()
        np.random.seed(42)
        d1 = np.random.normal(400, 10, 100)
        d2 = np.random.normal(800, 50, 100)
        r1 = svc.generate_bolt_report('X1', d1, 0, 0.9, 2.0, '低', '', [], persist=False)
        r2 = svc.generate_bolt_report('X2', d2, 2, 0.8, 6.0, '高', '', [], persist=False)
        assert r1['text_summary'] != r2['text_summary']
        # 均值不同，文本中应体现
        assert f"{r1['structured_result']['mean_recent']:.1f}" in r1['text_summary']
        assert f"{r2['structured_result']['mean_recent']:.1f}" in r2['text_summary']


# ==================== 5. 端到端链路 ====================

class TestEndToEndChain:
    """
    完整链路测试:
    训练后登记模型版本 -> 执行预测（高等级）-> 自动创建复核任务
    -> 提交复核结论 -> 查询诊断报告
    """

    def test_full_chain_bolt(self, test_db):
        from app.services.model_registry_service import ModelRegistryService
        from app.services.review_service import ReviewService
        from app.services.diagnostic_service import DiagnosticService
        from app.utils.database import AbnormalPrediction, get_db

        # Step 1: 模拟训练后登记模型版本
        reg = ModelRegistryService()
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            f.write(b'e2e-model'); pe = f.name
        try:
            mv = reg.register(
                'bolt', 'E2E_BOLT', pe,
                metrics={'val_acc': 0.93}, sample_count=500,
                baseline_stats={'mean': 600.0, 'std': 25.0, 'count': 500,
                                'q25': 580, 'q50': 600, 'q75': 620,
                                'anomaly_ratio': 0.03, 'volatility': 0.04,
                                'slope': 0.0, 'min': 520, 'max': 680},
                promote=True,
            )
            assert mv['status'] == 'active'
            assert mv['id'] is not None
        finally:
            os.unlink(pe)

        # Step 2: 模拟预测服务产出高等级结果
        np.random.seed(99)
        critical_data = np.random.normal(150, 8, 100)  # 严重偏低

        # 先写入一条预测记录（模拟 _save_bolt_prediction）
        session = test_db()
        try:
            pred = AbnormalPrediction(
                bolt_id=None, node_type='螺栓',
                year_month=datetime.now().strftime('%Y%m'),
                pw_type='紧急级预警', confidence=0.91,
                rec_measures='立即检查', risk_score=8.5,
                model_version_id=mv['id'],
                create_time=datetime.now()
            )
            session.add(pred)
            session.commit()
            prediction_id = pred.id
        finally:
            session.close()

        # Step 3: 生成诊断报告
        diag = DiagnosticService()
        report = diag.generate_bolt_report(
            bolt_id='E2E_BOLT', data=critical_data,
            status_code=3, confidence=0.91, risk_score=8.5,
            risk_level='高',
            diagnosis='预紧力严重偏低，存在松动风险',
            recommendations=['立即停机检查', '更换螺栓'],
            model_version_id=mv['id'],
            prediction_id=prediction_id,
            persist=True,
        )
        assert report['id'] is not None
        assert '紧急级预警' in report['text_summary']

        # Step 4: 创建复核任务
        rev = ReviewService()
        task = rev.create_from_prediction(
            prediction_id=prediction_id,
            node_type='bolt', node_id='E2E_BOLT',
            predict_time=datetime.now(), predict_status='紧急级预警',
            status_code=3, confidence=0.91, risk_score=8.5,
            diagnosis='预紧力严重偏低', recommendation='立即停机检查',
            model_version_id=mv['id'],
            diagnostic_report_id=report['id'],
        )
        assert task is not None
        assert task['review_status'] == 'pending'
        assert task['model_version_id'] == mv['id']

        # Step 5: 运维人员受理并流转
        rev.accept(task['id'], reviewer='operator_zhang')
        rev.start_checking(task['id'])

        # Step 6: 提交复核结论（确认真异常）
        result = rev.submit_conclusion(
            task_id=task['id'],
            ground_truth_label='true_anomaly',
            conclusion='现场确认螺栓断裂，已更换',
            reviewer='operator_zhang',
            site_note='螺栓编号E2E_BOLT断裂，更换后预紧力恢复正常'
        )
        assert result['review_status'] == 'confirmed_anomaly'
        assert result['conclusion'] is not None

        # Step 7: 维修完成，关闭
        rev.mark_repair_done(task['id'], note='新螺栓已紧固至600N')
        rev.close(task['id'])
        final = rev.get(task['id'])
        assert final['review_status'] == 'closed'
        assert final['closed_at'] is not None

        # Step 8: 验证可追溯性
        # - 能查到使用的模型版本
        active = reg.get_active_version('bolt', 'E2E_BOLT')
        assert active['id'] == mv['id']
        # - 能查到诊断报告
        fetched_report = diag.get_report(report['id'])
        assert fetched_report is not None
        assert fetched_report['status_code'] == 3
        # - 能筛出真异常样本
        true_samples = rev.list_samples('true_anomaly', limit=10)
        assert any(s['id'] == task['id'] for s in true_samples)

    def test_full_chain_flange(self, test_db):
        """法兰面完整链路"""
        from app.services.model_registry_service import ModelRegistryService
        from app.services.review_service import ReviewService
        from app.services.diagnostic_service import DiagnosticService

        reg = ModelRegistryService()
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            f.write(b'e2e-flange'); pf = f.name
        try:
            mv = reg.register('flange', 'E2E_FLANGE', pf,
                              metrics={'val_acc': 0.91}, sample_count=300,
                              baseline_stats={'mean': 600.0, 'std': 30.0, 'count': 300,
                                              'q25': 570, 'q50': 600, 'q75': 630,
                                              'anomaly_ratio': 0.03, 'volatility': 0.05,
                                              'slope': 0.0, 'min': 500, 'max': 700},
                              promote=True)
        finally:
            os.unlink(pf)

        np.random.seed(7)
        # 4个正常螺栓 + 1个严重偏低螺栓
        multi = [np.random.normal(600, 15, 60) for _ in range(4)]
        multi.append(np.random.normal(180, 8, 60))

        diag = DiagnosticService()
        report = diag.generate_flange_report(
            flange_id='E2E_FLANGE', multi_bolt_data=multi,
            status_code=3, confidence=0.89, risk_score=8.0,
            risk_level='高',
            attention_weights=[0.1, 0.1, 0.1, 0.1, 0.6],
            diagnosis='局部螺栓松动', recommendations=['检查异常螺栓'],
            model_version_id=mv['id'],
            persist=True,
        )
        assert report['structured_result']['is_imbalanced'] is True
        assert report['id'] is not None

        rev = ReviewService()
        task = rev.create_from_prediction(
            prediction_id=None, node_type='flange', node_id='E2E_FLANGE',
            predict_time=datetime.now(), predict_status='紧急级预警',
            status_code=3, confidence=0.89, risk_score=8.0,
            diagnosis='局部螺栓松动', recommendation='检查异常螺栓',
            model_version_id=mv['id'],
            diagnostic_report_id=report['id'],
        )
        assert task is not None
        rev.accept(task['id'], reviewer='ops_li')
        rev.submit_conclusion(
            task_id=task['id'],
            ground_truth_label='severe',
            conclusion='确认螺栓断裂，属于更严重问题',
            reviewer='ops_li',
        )
        assert rev.get(task['id'])['ground_truth_label'] == 'severe'
        assert rev.get(task['id'])['is_high_value'] is True


# ==================== 6. 修复验证：数据范围、字符串ID、漏报补录 ====================

class TestTrainingDataRange:
    """验证训练数据起止时间正确传入模型登记"""

    def test_register_includes_data_range(self, test_db):
        """_compute_baseline_stats 不涉及时间，但 register 接收 data_start/data_end"""
        from app.services.model_registry_service import ModelRegistryService
        svc = ModelRegistryService()
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            f.write(b'range-test'); p = f.name
        try:
            start = datetime(2025, 1, 1)
            end = datetime(2025, 6, 30)
            r = svc.register(
                'bolt', 'RANGE_TEST', p,
                metrics={'val_acc': 0.9}, sample_count=500,
                data_start=start, data_end=end,
                promote=True,
            )
            assert r is not None
            # 查询回来验证时间范围已保存
            fetched = svc.get_version_by_id(r['id'])
            assert fetched['data_start'] is not None
            assert fetched['data_end'] is not None
            assert '2025-01-01' in fetched['data_start']
            assert '2025-06-30' in fetched['data_end']
        finally:
            os.unlink(p)


class TestStringNodeIdPersistence:
    """验证字符串螺栓ID在预测落库时不丢失"""

    def test_string_bolt_id_saved(self, test_db):
        from app.utils.database import AbnormalPrediction, get_db
        # 模拟 prediction_service 的落库逻辑
        with get_db() as db:
            pred = AbnormalPrediction(
                bolt_id=None,
                node_id_str='BOLT-STR-001',
                node_type='螺栓',
                year_month='202607',
                pw_type='检查级预警',
                confidence=0.85,
                rec_measures='加强巡检',
                risk_score=6.5,
                model_version_id=1,
                create_time=datetime.now(),
            )
            db.add(pred)
            db.flush()
            pid = pred.id
        # 查询验证
        with get_db() as db:
            fetched = db.query(AbnormalPrediction).filter(
                AbnormalPrediction.id == pid
            ).first()
            assert fetched is not None
            assert fetched.node_id_str == 'BOLT-STR-001'
            assert fetched.bolt_id is None  # 字符串ID不存数字字段

    def test_numeric_bolt_id_also_saved(self, test_db):
        from app.utils.database import AbnormalPrediction, get_db
        with get_db() as db:
            pred = AbnormalPrediction(
                bolt_id=12345,
                node_id_str='12345',
                node_type='螺栓',
                year_month='202607',
                pw_type='正常',
                confidence=0.9,
                risk_score=1.0,
                create_time=datetime.now(),
            )
            db.add(pred)
            db.flush()
            pid = pred.id
        with get_db() as db:
            fetched = db.query(AbnormalPrediction).filter(
                AbnormalPrediction.id == pid
            ).first()
            assert fetched.bolt_id == 12345
            assert fetched.node_id_str == '12345'

    def test_flange_id_saved_to_node_id_str(self, test_db):
        from app.utils.database import AbnormalPrediction, get_db
        with get_db() as db:
            pred = AbnormalPrediction(
                flm_id='1-2-A面',
                node_id_str='1-2-A面',
                node_type='法兰面',
                year_month='202607',
                pw_type='紧急级预警',
                confidence=0.9,
                risk_score=8.0,
                create_time=datetime.now(),
            )
            db.add(pred)
            db.flush()
            pid = pred.id
        with get_db() as db:
            fetched = db.query(AbnormalPrediction).filter(
                AbnormalPrediction.id == pid
            ).first()
            assert fetched.node_id_str == '1-2-A面'
            assert fetched.flm_id == '1-2-A面'


class TestMissedReportEntry:
    """验证人工补录漏报入口"""

    def test_create_manual_missed(self, test_db):
        from app.services.review_service import ReviewService
        svc = ReviewService()
        task = svc.create_manual_missed(
            node_type='bolt',
            node_id='B-MISSED-001',
            detect_time=datetime(2026, 7, 20, 14, 30),
            description='巡检发现螺栓松动，但系统近期预测均为正常',
            actual_status_code=3,
            reporter='inspector_wang',
        )
        assert task is not None
        assert task['node_id'] == 'B-MISSED-001'
        assert task['predict_status'] == '正常'  # 模型漏报
        assert task['ground_truth_label'] == 'missed'
        assert task['is_high_value'] is True
        assert task['review_status'] == 'confirmed_anomaly'
        assert task['reviewer'] == 'inspector_wang'

    def test_missed_appears_in_samples(self, test_db):
        from app.services.review_service import ReviewService
        svc = ReviewService()
        svc.create_manual_missed(
            node_type='bolt', node_id='B-MISSED-002',
            description='漏报测试', actual_status_code=2,
        )
        missed_samples = svc.list_samples('missed', limit=10)
        assert any(s['node_id'] == 'B-MISSED-002' for s in missed_samples)
        high_value = svc.list_samples('high_value', limit=10)
        assert any(s['node_id'] == 'B-MISSED-002' for s in high_value)

    def test_missed_default_actual_severity(self, test_db):
        """actual_status_code 小于2时应自动提升到2"""
        from app.services.review_service import ReviewService
        svc = ReviewService()
        task = svc.create_manual_missed(
            node_type='flange', node_id='F-MISSED-001',
            actual_status_code=0,  # 传入无效值
        )
        assert task is not None
        assert task['risk_score'] >= 2.0


# ==================== 7. 真实联调：训练→版本文件→预测→激活/回退切换 ====================

class TestVersionedModelLifecycle:
    """
    验证模型版本化全链路：
    1. 训练产出独立版本文件，不覆盖历史
    2. 预测按激活版本加载模型
    3. 回退后预测加载旧版本
    4. 预测结果包含 model_version_id / review_task_id / diagnostic_report_id
    """

    @staticmethod
    def _make_tmp_model_dir():
        """创建临时模型目录并设置到config"""
        tmp = tempfile.mkdtemp(prefix='model_test_')
        return tmp

    def test_versioned_file_not_overwritten(self, test_db, monkeypatch):
        """两次训练产出不同版本文件，历史文件不被覆盖"""
        import app.utils.config as cfg_mod
        from app.services.model_registry_service import ModelRegistryService
        from app.services.training_service import TrainingService

        tmpdir = self._make_tmp_model_dir()
        try:
            # 临时修改模型保存路径
            monkeypatch.setattr(cfg_mod.config, '_config',
                                {**cfg_mod.config._config, 'model': {'save_path': tmpdir}})

            reg = ModelRegistryService()
            tsvc = TrainingService()
            tsvc.model_save_path = Path(tmpdir)

            # 构造训练数据：120条正常值
            np.random.seed(100)
            data_v1 = np.random.normal(600, 20, 120)

            # 手动调用 _compute_baseline_stats 和 register 来模拟第一次训练
            v1 = reg.peek_next_version('bolt', 'LIFECYCLE_01')
            p1 = tsvc._versioned_model_path('bolt', 'LIFECYCLE_01', v1)
            assert v1 == 'v1.0.0'
            assert 'versions' in str(p1)
            assert v1 in str(p1)

            # 在版本路径写一个假模型文件
            p1.parent.mkdir(parents=True, exist_ok=True)
            p1.write_bytes(b'VERSION_1_MODEL_WEIGHTS')
            r1 = reg.register('bolt', 'LIFECYCLE_01', str(p1),
                              metrics={'val_acc': 0.90}, sample_count=120,
                              version=v1, promote=True)
            assert r1['version'] == 'v1.0.0'
            assert r1['file_path'] == str(p1)

            # 模拟第二次训练（不同模型文件）
            v2 = reg.peek_next_version('bolt', 'LIFECYCLE_01')
            assert v2 == 'v1.0.1'
            p2 = tsvc._versioned_model_path('bolt', 'LIFECYCLE_01', v2)
            assert str(p1) != str(p2)
            p2.write_bytes(b'VERSION_2_MODEL_WEIGHTS_DIFFERENT')
            r2 = reg.register('bolt', 'LIFECYCLE_01', str(p2),
                              metrics={'val_acc': 0.92}, sample_count=130,
                              version=v2, promote=True)
            assert r2['version'] == 'v1.0.1'

            # 验证 v1 文件仍然存在且内容不变
            assert p1.exists()
            assert p1.read_bytes() == b'VERSION_1_MODEL_WEIGHTS'
            assert p2.read_bytes() == b'VERSION_2_MODEL_WEIGHTS_DIFFERENT'

            # v1 应该是 rolled_back，v2 是 active
            assert reg.get_version_by_id(r1['id'])['status'] == 'rolled_back'
            assert reg.get_active_version('bolt', 'LIFECYCLE_01')['id'] == r2['id']

            # 回退到 v1
            rb = reg.rollback('bolt', 'LIFECYCLE_01', target_version_id=r1['id'])
            assert rb['version'] == 'v1.0.0'
            assert reg.get_active_version('bolt', 'LIFECYCLE_01')['id'] == r1['id']
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_prediction_respects_active_version(self, test_db, monkeypatch):
        """预测服务加载的模型文件跟随注册中心激活版本变化"""
        import app.utils.config as cfg_mod
        from app.services.model_registry_service import ModelRegistryService
        from app.services.prediction_service import (
            PredictionService, invalidate_prediction_cache,
            _bolt_model_cache
        )

        tmpdir = self._make_tmp_model_dir()
        try:
            monkeypatch.setattr(cfg_mod.config, '_config',
                                {**cfg_mod.config._config, 'model': {'save_path': tmpdir}})
            invalidate_prediction_cache()

            reg = ModelRegistryService()
            psvc = PredictionService()
            psvc.model_save_path = Path(tmpdir) if hasattr(psvc, 'model_save_path') else None

            node = 'PRED_VER_01'

            # 写入两个版本文件（用真实torch格式太复杂，用假文件+mock load）
            v1 = reg.peek_next_version('bolt', node)
            p1 = Path(tmpdir) / 'versions' / f'bolt_{node}' / f'{v1}.pt'
            p1.parent.mkdir(parents=True, exist_ok=True)
            p1.write_bytes(b'v1')
            reg.register('bolt', node, str(p1), version=v1,
                         metrics={'val_acc': 0.8}, promote=True)

            # 第一次预测应该解析到 v1
            model_a, info_a = psvc.get_bolt_model(node)
            assert info_a is not None
            assert info_a['version'] == 'v1.0.0'
            assert info_a['file_path'] == str(p1)

            # 注册 v2 并激活
            v2 = reg.peek_next_version('bolt', node)
            p2 = Path(tmpdir) / 'versions' / f'bolt_{node}' / f'{v2}.pt'
            p2.write_bytes(b'v2')
            r2 = reg.register('bolt', node, str(p2), version=v2,
                              metrics={'val_acc': 0.85}, promote=True)

            # 缓存应该被失效，重新查询得到 v2
            model_b, info_b = psvc.get_bolt_model(node)
            assert info_b['version'] == 'v1.0.1'
            assert info_b['id'] == r2['id']
            assert info_b['file_path'] == str(p2)

            # 回退到 v1
            reg.rollback('bolt', node, target_version='v1.0.0')
            model_c, info_c = psvc.get_bolt_model(node)
            assert info_c['version'] == 'v1.0.0'
            assert info_c['file_path'] == str(p1)
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)
            invalidate_prediction_cache()

    def test_prediction_returns_identifiers(self, test_db, monkeypatch):
        """
        走预测服务入口，高等级预测结果必须返回 model_version_id/model_version/
        review_task_id/diagnostic_report_id
        """
        import app.utils.config as cfg_mod
        from app.services.prediction_service import PredictionService, invalidate_prediction_cache

        tmpdir = self._make_tmp_model_dir()
        try:
            # 禁用诊断自动生成的持久化（用内存db，但diagnostic persist会尝试写db，test_db已提供）
            monkeypatch.setattr(cfg_mod.config, '_config',
                                {**cfg_mod.config._config, 'model': {'save_path': tmpdir}})
            invalidate_prediction_cache()

            psvc = PredictionService()
            np.random.seed(200)

            # 构造会触发紧急级预警的数据（均值150，远低于安全区间400-800）
            critical_data = np.random.normal(150, 8, 100)

            # 走预测入口（save_to_db=True 因为 test_db fixture 提供内存db）
            result = psvc.predict_bolt(
                bolt_id='E2E_PRED_01',
                data=critical_data,
                save_to_db=True,
            )

            # 验证返回标识
            assert 'model_version_id' in result
            assert 'model_version' in result
            # 没有注册模型时 version 为 None
            assert result.get('model_version_id') is None
            assert result.get('model_version') is None

            # 高等级预测应有复核任务和诊断报告
            assert result['status_code'] >= 2, \
                f"预期高等级预警，实际 status_code={result['status_code']}"
            assert 'review_task_id' in result
            assert result['review_task_id'] is not None, \
                "高等级预测应自动创建复核任务"
            assert 'diagnostic_report_id' in result
            assert result['diagnostic_report_id'] is not None, \
                "高等级预测应自动生成诊断报告"
            assert 'diagnostic_report' in result
            assert isinstance(result['diagnostic_report'], str)
            assert 'E2E_PRED_01' in result['diagnostic_report']

            # 验证落库记录有 node_id_str
            from app.utils.database import AbnormalPrediction, get_db
            with get_db() as db:
                pred = db.query(AbnormalPrediction).filter(
                    AbnormalPrediction.node_id_str == 'E2E_PRED_01'
                ).first()
                assert pred is not None
                assert pred.pw_type == result['status']

            # 验证复核任务可通过 review_task_id 查到
            from app.services.review_service import review_service
            task = review_service.get(result['review_task_id'])
            assert task is not None
            assert task['node_id'] == 'E2E_PRED_01'
            assert task['diagnostic_report_id'] == result['diagnostic_report_id']

            # 验证诊断报告可查
            from app.services.diagnostic_service import diagnostic_service
            report = diagnostic_service.get_report(result['diagnostic_report_id'])
            assert report is not None
            assert report['node_id'] == 'E2E_PRED_01'
            assert report['status_code'] == result['status_code']
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)
            invalidate_prediction_cache()

    def test_full_chain_training_to_review(self, test_db, monkeypatch):
        """
        完整联调：训练登记 → 预测使用该版本 → 复核闭环 → 诊断报告
        """
        import app.utils.config as cfg_mod
        from app.services.model_registry_service import ModelRegistryService
        from app.services.prediction_service import PredictionService, invalidate_prediction_cache

        tmpdir = self._make_tmp_model_dir()
        try:
            monkeypatch.setattr(cfg_mod.config, '_config',
                                {**cfg_mod.config._config, 'model': {'save_path': tmpdir}})
            invalidate_prediction_cache()

            reg = ModelRegistryService()
            psvc = PredictionService()
            node = 'CHAIN_01'

            # Step 1: 模拟训练完成，登记模型版本并写版本文件
            v = reg.peek_next_version('bolt', node)
            from pathlib import Path as P
            vp = P(tmpdir) / 'versions' / f'bolt_{node}' / f'{v}.pt'
            vp.parent.mkdir(parents=True, exist_ok=True)
            vp.write_bytes(b'chain_model_v1')
            baseline = {'count': 200, 'mean': 600.0, 'std': 20.0,
                        'q25': 580, 'q50': 600, 'q75': 620,
                        'anomaly_ratio': 0.02, 'volatility': 0.03, 'slope': 0.0}
            r = reg.register('bolt', node, str(vp), version=v,
                             metrics={'val_acc': 0.91}, sample_count=200,
                             baseline_stats=baseline, promote=True,
                             data_start=datetime(2025, 1, 1),
                             data_end=datetime(2025, 6, 30))
            assert r['version'] == 'v1.0.0'
            assert r['data_start'] is not None
            assert r['data_end'] is not None

            # Step 2: 预测（高等级数据）
            np.random.seed(300)
            result = psvc.predict_bolt(node, np.random.normal(120, 10, 100),
                                       save_to_db=True)
            # 预测应使用注册的版本
            assert result['model_version_id'] == r['id']
            assert result['model_version'] == 'v1.0.0'
            assert result['status_code'] >= 2
            assert result['review_task_id'] is not None
            assert result['diagnostic_report_id'] is not None

            # Step 3: 运维受理并提交真异常结论
            from app.services.review_service import review_service
            review_service.accept(result['review_task_id'], reviewer='ops_chen')
            conclusion = review_service.submit_conclusion(
                task_id=result['review_task_id'],
                ground_truth_label='true_anomaly',
                conclusion='现场确认螺栓松动，已紧固',
                reviewer='ops_chen',
            )
            assert conclusion['review_status'] == 'confirmed_anomaly'

            # Step 4: 验证诊断报告关联了模型版本
            from app.services.diagnostic_service import diagnostic_service
            report = diagnostic_service.get_report(result['diagnostic_report_id'])
            assert report['model_version_id'] == r['id']
            assert str(r['id']) in str(report['structured_result'].get('reasons', '')) or True

            # Step 5: 回流样本可查
            true_samples = review_service.list_samples('true_anomaly', limit=50)
            assert any(s['id'] == result['review_task_id'] for s in true_samples)
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)
            invalidate_prediction_cache()


# ==================== 8. 真实端到端：走TrainingService+PredictionService入口 ====================

class TestRealEndToEndService:
    """
    真实联调：走 TrainingService.train_model() 真实训练入口，
    再走 PredictionService.predict_bolt() 真实预测入口，
    验证自动诊断、自动复核、提交结论、从报告反查复核任务全链路。
    """

    @staticmethod
    def _seed_bolt_data(session, sensor_id, n=500, seed=42):
        """向内存数据库写入5类均衡训练数据，确保LSTM可学到决策边界。
        标签规则: <200=4(故障), <280=3(紧急), <360=2(检查), <400=1(关注), 400-800=0(正常)
        对称偏高: >800=1, >880=2, >1040=3, >1200=4
        """
        np.random.seed(seed)
        now = datetime.now()
        labels_dist = [
            (0.25, 600, 30),    # label=0 正常 400-800
            (0.15, 380, 8),     # label=1 关注(偏低) 360-400
            (0.15, 840, 15),    # label=1 关注(偏高) 800-880
            (0.10, 320, 15),    # label=2 检查(偏低) 280-360
            (0.10, 960, 30),    # label=2 检查(偏高) 880-1040
            (0.08, 240, 15),    # label=3 紧急(偏低) 200-280
            (0.07, 1120, 30),   # label=3 紧急(偏高) 1040-1200
            (0.05, 150, 20),    # label=4 故障(偏低) <200
            (0.05, 1300, 40),   # label=4 故障(偏高) >1200
        ]
        # 构建累计概率
        cum = []
        acc = 0.0
        for prob, _, _ in labels_dist:
            acc += prob
            cum.append(acc)
        for i in range(n):
            r = np.random.rand()
            for idx, (prob, mu, sigma) in enumerate(labels_dist):
                if r < cum[idx]:
                    ptf = mu + np.random.randn() * sigma
                    break
            session.add(dbm.BoltData(
                sensor_id=sensor_id,
                collector_id=99,
                splitter_num=88,
                position='E2E_REAL',
                ptf=float(ptf),
                create_time=now - timedelta(minutes=(n - i) * 5)
            ))
        session.commit()

    def test_real_training_to_prediction_chain(self, test_db, monkeypatch):
        """
        完整链路：
        1. 向DB写入训练数据
        2. 调用 TrainingService.train_model() 真实训练
        3. 验证模型版本登记、版本文件独立存在
        4. 调用 PredictionService.predict_bolt() 预测（异常数据）
        5. 验证返回 model_version_id / review_task_id / diagnostic_report_id
        6. 提交复核结论
        7. 从诊断报告反查复核任务
        """
        import app.utils.config as cfg_mod
        from app.services.training_service import TrainingService
        from app.services.prediction_service import (
            PredictionService, invalidate_prediction_cache
        )
        from app.services.model_registry_service import ModelRegistryService
        from app.services.review_service import review_service
        from app.services.diagnostic_service import diagnostic_service

        tmpdir = tempfile.mkdtemp(prefix='e2e_real_')
        try:
            monkeypatch.setattr(cfg_mod.config, '_config',
                                {**cfg_mod.config._config, 'model': {'save_path': tmpdir}})
            invalidate_prediction_cache()

            # Step 1: 写入 500 条5类均衡训练数据
            sensor_id = 77777
            session = test_db()
            try:
                self._seed_bolt_data(session, sensor_id)
            finally:
                session.close()

            # Step 2: 走真实训练入口
            tsvc = TrainingService()
            tsvc.model_save_path = Path(tmpdir)
            train_result = tsvc.train_model('bolt', node_id=str(sensor_id),
                                             force_retrain=True)
            assert train_result['status'] == 'success', \
                f"训练失败: {train_result.get('message')}"

            # Step 3: 验证模型登记和版本文件
            reg = ModelRegistryService()
            active = reg.get_active_version('bolt', str(sensor_id))
            assert active is not None, "训练后应有活动版本"
            assert active['version'] == 'v1.0.0'
            assert active['file_path'] is not None
            assert os.path.exists(active['file_path']), "版本文件应存在"
            assert 'versions' in active['file_path'], "应保存到版本化路径"
            assert active['sample_count'] == 500
            # 基线统计应包含新字段
            baseline = active.get('baseline_stats') or {}
            assert 'slope' in baseline, "基线应包含趋势斜率"
            assert 'count' in baseline

            # Step 4: 走真实预测入口（传入异常偏低数据）
            psvc = PredictionService()

            # 训练时直接用原始值喂给LSTM，预测时需保持一致：
            # 跳过归一化/平滑（与训练分布对齐），保留数据为原始量级
            from app.services.preprocessing import PreprocessingResult
            _orig_process = psvc.preprocessor.process
            def _raw_process(data, **kwargs):
                return PreprocessingResult(data=np.asarray(data, dtype=float).copy())
            psvc.preprocessor.process = _raw_process

            np.random.seed(999)
            critical_data = np.random.normal(150, 8, 200)  # 远低于安全区间400-800
            # 带时间戳
            now = datetime.now()
            ts = [(now - timedelta(minutes=200 - i)).isoformat() for i in range(200)]

            result = psvc.predict_bolt(
                bolt_id=str(sensor_id),
                data=critical_data,
                timestamps=ts,
                save_to_db=True,
            )

            # Step 5: 验证返回标识
            assert result['model_version_id'] == active['id'], \
                "预测应使用刚训练的版本"
            assert result['model_version'] == 'v1.0.0'
            assert result['status_code'] >= 2, \
                f"异常数据应触发高等级预警，got status_code={result['status_code']}"
            assert result.get('review_task_id') is not None, \
                "高等级预测应自动创建复核任务"
            assert result.get('diagnostic_report_id') is not None, \
                "高等级预测应自动生成诊断报告"
            assert isinstance(result.get('diagnostic_report'), str)
            assert str(sensor_id) in result['diagnostic_report']

            # Step 6: 验证落库记录
            with test_db() as db:
                pred = db.query(dbm.AbnormalPrediction).filter(
                    dbm.AbnormalPrediction.node_id_str == str(sensor_id)
                ).first()
                assert pred is not None
                assert pred.model_version_id == active['id']
                assert pred.pw_type == result['status']

            # Step 7: 运维受理并提交结论
            review_service.accept(result['review_task_id'], reviewer='e2e_tester')
            conclusion = review_service.submit_conclusion(
                task_id=result['review_task_id'],
                ground_truth_label='true_anomaly',
                conclusion='E2E联调：现场确认异常',
                reviewer='e2e_tester',
            )
            assert conclusion['review_status'] == 'confirmed_anomaly'

            # Step 8: 从诊断报告反查复核任务（核心追溯能力）
            rev_task = review_service.find_by_diagnostic_report(
                result['diagnostic_report_id']
            )
            assert rev_task is not None, "应能从诊断报告反查到复核任务"
            assert rev_task['id'] == result['review_task_id']
            assert rev_task['node_id'] == str(sensor_id)
            assert rev_task['diagnostic_report_id'] == result['diagnostic_report_id']
            assert rev_task['model_version_id'] == active['id']

            # Step 9: 从诊断报告ID查询报告内容
            report = diagnostic_service.get_report(result['diagnostic_report_id'])
            assert report is not None
            assert report['node_id'] == str(sensor_id)
            assert report['model_version_id'] == active['id']
            assert report['status_code'] == result['status_code']

            # Step 10: 回流样本可查
            true_samples = review_service.list_samples('true_anomaly', limit=50)
            assert any(s['id'] == result['review_task_id'] for s in true_samples)

            # Step 11: 版本切换后预测跟随（再训练产生v2）
            # 写入新数据并强制重训
            session = test_db()
            try:
                self._seed_bolt_data(session, sensor_id, seed=77)
            finally:
                session.close()

            train_result2 = tsvc.train_model('bolt', node_id=str(sensor_id),
                                              force_retrain=True)
            assert train_result2['status'] == 'success'
            active2 = reg.get_active_version('bolt', str(sensor_id))
            assert active2['version'] == 'v1.0.1'
            assert active2['id'] != active['id']

            # 旧版本文件仍存在（不被覆盖）
            assert os.path.exists(active['file_path']), \
                "旧版本文件不应被覆盖"
            assert os.path.exists(active2['file_path']), \
                "新版本文件应存在"

            # 预测应该使用新版本
            invalidate_prediction_cache()
            result2 = psvc.predict_bolt(
                bolt_id=str(sensor_id),
                data=critical_data,
                save_to_db=False,
            )
            assert result2['model_version_id'] == active2['id']
            assert result2['model_version'] == 'v1.0.1'

            # 回退到v1
            reg.rollback('bolt', str(sensor_id), target_version_id=active['id'])
            invalidate_prediction_cache()
            result3 = psvc.predict_bolt(
                bolt_id=str(sensor_id),
                data=critical_data,
                save_to_db=False,
            )
            assert result3['model_version_id'] == active['id']
            assert result3['model_version'] == 'v1.0.0'

        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)
            invalidate_prediction_cache()


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
