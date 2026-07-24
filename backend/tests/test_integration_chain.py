"""
主链路真实集成测试（增强版闭环）

与 test_enhancements.py（纯函数/内存降级）不同，本测试**真正走训练与预测主链路**：
将内存 SQLite 绑定到全局 db_manager，然后依次调用真实入口:

    TrainingService.train_model  -> 训练并自动登记模型版本
    PredictionService.predict_bolt -> 预测入库(带模型版本) + 高等级自动建复核任务 + 诊断报告
    ReviewService.submit_review  -> 提交复核结论
    DiagnosisService.get_reports -> 回查诊断报告
    ModelRegistryService.get_prediction_trace -> 历史预测的模型版本追溯

并额外覆盖三种更接近现场的场景:
1. 数据库降级：db 未连接时预测仍返回，复核任务落内存，API 不崩
2. 版本回退后历史记录不串账：老预测仍指向其当时版本，回退只改“当前生效版本”
3. 批量预测下高等级结果不漏建复核任务：多节点混合严重度，复核任务数 == 高等级数

关于 ML 内核依赖:
- 优先使用真实 torch/prophet 模型走完整主链路。
- 当环境缺少 torch/prophet 时，安装**轻量假内核**（仅替换神经网络/时序预测这一层），
  真实的 TrainingService/PredictionService/ModelRegistry/Review/Diagnosis/DB 编排代码
  仍然全部执行——因此主链路闭环依然被真实覆盖，而非跳过。
  假模型完整实现了服务层实际调用的接口：
  train()/predict()/save()/load()/load_or_create()/is_trained/get_recommendation()。
"""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ============================================================
# ML 内核依赖处理：真实优先，缺失则装轻量假内核
# ============================================================

def _install_fake_ml_kernels():
    """
    在缺少 torch/prophet 时，向 sys.modules 注入轻量假模型模块，
    使真实服务层可导入并执行。仅替换“模型内核”，不改动任何业务编排。
    返回 True 表示使用了假内核。
    """
    have_torch = True
    try:
        import torch  # noqa: F401
    except Exception:
        have_torch = False

    if have_torch:
        return False

    STATUS_LABELS = {0: '正常', 1: '关注级预警', 2: '检查级预警',
                     3: '紧急级预警', 4: '故障'}
    FAULT_TYPES = {'L': '松动', 'O': '过载', 'B': '断裂'}

    RECS = {
        0: "继续正常监测，保持当前维护计划。",
        1: "加强监测频率，记录异常特征，关注后续变化趋势。",
        2: "组织专业检查，判定异常类型，制定维护方案。",
        3: "立即实施处理措施，防止事故扩大，考虑临时停机检修。",
        4: "紧急停机处理，排查故障原因，更换损坏部件。",
    }

    # ---- 假 bolt_lstm 模块 ----
    bolt_mod = types.ModuleType("app.models.bolt_lstm")
    bolt_mod.STATUS_LABELS = STATUS_LABELS
    bolt_mod.FAULT_TYPES = FAULT_TYPES

    class _FakeBolt:
        """轻量螺栓模型：训练=拟合正常区间；预测=规则判级，接口对齐真实模型"""

        def __init__(self, bolt_id=None):
            self.bolt_id = bolt_id
            self.is_trained = False
            self.training_history = []
            self._min = 400.0
            self._max = 800.0

        def train(self, train_data, train_labels=None, **kwargs):
            arr = np.asarray(train_data, dtype=float)
            arr = arr[~np.isnan(arr)]
            if arr.size:
                mean, std = float(np.mean(arr)), float(np.std(arr))
                self._min, self._max = mean - 3 * std, mean + 3 * std
            self.is_trained = True
            hist = {'train_loss': [0.2], 'val_loss': [0.25],
                    'train_acc': [0.9], 'val_acc': [0.88]}
            self.training_history = hist
            return hist

        def _judge(self, data):
            arr = np.asarray(data, dtype=float)
            arr = arr[~np.isnan(arr)]
            mean = float(np.mean(arr)) if arr.size else 0.0
            lo, hi = self._min, self._max
            span = (hi - lo) or 1.0
            if mean < lo - 0.5 * span or mean > hi + 0.5 * span:
                return 4, 0.9
            if mean < lo - 0.2 * span or mean > hi + 0.2 * span:
                return 3, 0.66
            if mean < lo or mean > hi:
                return 2, 0.7
            return 0, 0.95

        def predict(self, data, return_proba=False):
            code, conf = self._judge(data)
            probs = np.zeros(5, dtype=float)
            probs[code] = conf
            if return_proba:
                return code, conf, probs
            return code, conf, None

        def get_recommendation(self, class_id, confidence):
            base = RECS.get(class_id, "请联系技术人员进行评估。")
            if confidence < 0.7:
                base += f" 注意：预测置信度较低({confidence:.1%})，建议人工复核。"
            return base

        def save(self, path=None):
            from pathlib import Path as _P
            from app.utils.config import config as _cfg
            if path is None:
                d = _P(_cfg.get('model.save_path', './trained_models'))
                d.mkdir(parents=True, exist_ok=True)
                path = str(d / f"bolt_lstm_{self.bolt_id or 'default'}.pt")
            with open(path, 'wb') as f:
                f.write(b"fake-bolt-model")
            return path

        def load(self, path):
            self.is_trained = True

        @classmethod
        def load_or_create(cls, bolt_id):
            from pathlib import Path as _P
            from app.utils.config import config as _cfg
            m = cls(bolt_id=bolt_id)
            p = _P(_cfg.get('model.save_path', './trained_models')) / f"bolt_lstm_{bolt_id}.pt"
            if p.exists():
                m.load(str(p))
            return m

    bolt_mod.BoltLSTMModel = _FakeBolt

    # ---- 假 flange_attention 模块 ----
    flange_mod = types.ModuleType("app.models.flange_attention")

    class _FakeFlange:
        def __init__(self, flange_id=None):
            self.flange_id = flange_id
            self.is_trained = False
            self.training_history = []
            self.correlation_matrix = None
            self.bolt_ids = []

        def train(self, train_data, train_labels=None, **kwargs):
            self.is_trained = True
            hist = {'train_loss': [0.3], 'val_loss': [0.3],
                    'train_acc': [0.85], 'val_acc': [0.82]}
            self.training_history = hist
            return hist

        def predict(self, multi_bolt_data, return_attention=False):
            means = [float(np.mean(np.asarray(b, dtype=float))) for b in multi_bolt_data]
            worst = 0
            for m in means:
                if m < 300 or m > 1000:
                    worst = max(worst, 3)
                elif m < 400 or m > 800:
                    worst = max(worst, 2)
            conf = 0.7
            attn = np.ones(len(multi_bolt_data)) / max(1, len(multi_bolt_data))
            if return_attention:
                return worst, conf, attn
            return worst, conf, None

        def get_recommendation(self, class_id, confidence):
            return RECS.get(class_id, "请联系技术人员评估。")

        def save(self, path=None):
            from pathlib import Path as _P
            from app.utils.config import config as _cfg
            if path is None:
                d = _P(_cfg.get('model.save_path', './trained_models'))
                d.mkdir(parents=True, exist_ok=True)
                path = str(d / f"flange_attention_{self.flange_id or 'default'}.pt")
            with open(path, 'wb') as f:
                f.write(b"fake-flange-model")
            return path

        def load(self, path):
            self.is_trained = True

        @classmethod
        def load_or_create(cls, flange_id):
            return cls(flange_id=flange_id)

    flange_mod.FlangeAttentionModel = _FakeFlange

    # ---- 假 prophet_forecaster 模块 ----
    prophet_mod = types.ModuleType("app.models.prophet_forecaster")

    class _FakeProphet:
        def predict_status(self, historical_data, historical_timestamps, days=30):
            return {
                'pw_type': '正常', 'fault_type': None,
                'begin_time': None, 'end_time': None, 'confidence': 0.6,
                'rec_measures': '保持常规监测。',
                'forecast_dates': [], 'forecast_values': np.array([]),
            }

    prophet_mod.ProphetForecaster = _FakeProphet

    sys.modules["app.models.bolt_lstm"] = bolt_mod
    sys.modules["app.models.flange_attention"] = flange_mod
    sys.modules["app.models.prophet_forecaster"] = prophet_mod
    return True


USING_FAKE_KERNEL = _install_fake_ml_kernels()
# 预处理需要 scikit-learn；缺失则跳过整组集成测试
pytest.importorskip("sklearn", reason="集成测试的预处理依赖 scikit-learn")


# ==================== 公共夹具 ====================

def _bind_memory_db():
    """把共享内存 SQLite 绑定到全局 db_manager，返回 engine"""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool
    from app.utils.database import db_manager, Base

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    db_manager._engine = engine
    db_manager._session_factory = sessionmaker(bind=engine)
    db_manager._is_connected = True
    return engine


def _unbind_db():
    """断开 db_manager，模拟数据库不可用"""
    from app.utils.database import db_manager
    db_manager._engine = None
    db_manager._session_factory = None
    db_manager._is_connected = False


def _isolate_model_paths(tmp_path):
    """把模型保存路径与版本管理器指向临时目录，避免污染工程目录"""
    from app.utils.config import config
    import app.core.model_version as mv_mod
    import app.services.model_registry_service as reg_mod

    models_dir = tmp_path / "trained_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    config._config.setdefault("model", {})["save_path"] = str(models_dir)
    config._config["model"].setdefault("training", {})
    config._config["model"]["training"]["epochs"] = 3
    config._config["model"]["training"]["early_stopping_patience"] = 2

    new_vm = mv_mod.ModelVersionManager(base_path=str(models_dir))
    mv_mod.version_manager = new_vm
    reg_mod.version_manager = new_vm
    reg_mod.ModelRegistryService._memory_store = {}
    return models_dir


def _seed_bolt_data(engine, sensor_id, values, start="2025-04-01 00:00:00"):
    """向 sc_bolt_data 写入某螺栓的时序数据"""
    from datetime import datetime, timedelta
    from sqlalchemy.orm import sessionmaker
    from app.utils.database import BoltData

    Session = sessionmaker(bind=engine)
    s = Session()
    base = datetime.strptime(start, "%Y-%m-%d %H:%M:%S")
    try:
        for i, v in enumerate(values):
            s.add(BoltData(
                sensor_id=sensor_id, collector_id=123, splitter_num=456,
                position="A面", ptf=float(v),
                create_time=base + timedelta(minutes=i),
            ))
        s.commit()
    finally:
        s.close()


@pytest.fixture(autouse=True)
def _reset_review_memory():
    """每个用例前清空复核/重训内存存储，避免串扰"""
    from app.services.review_service import ReviewService
    ReviewService._memory_tasks = []
    ReviewService._memory_retrain = []
    ReviewService._memory_seq = {'task': 0, 'retrain': 0}
    yield


# ==================== 集成用例 ====================

class TestRealMainChain:
    """训练登记 -> 预测入库 -> 自动建复核 -> 提交结论 -> 回查诊断与版本追溯"""

    def test_full_chain(self, tmp_path):
        _isolate_model_paths(tmp_path)
        engine = _bind_memory_db()
        try:
            from app.services.training_service import TrainingService
            from app.services.prediction_service import PredictionService
            from app.services.model_registry_service import ModelRegistryService
            from app.services.review_service import (
                ReviewService, STATUS_ACKNOWLEDGED, STATUS_INSPECTING,
                STATUS_CONFIRMED_ANOMALY,
            )
            from app.services.diagnosis_service import DiagnosisService

            sensor_id = 1001
            rng = np.random.RandomState(0)
            train_vals = 600 + rng.randn(160) * 15
            _seed_bolt_data(engine, sensor_id, train_vals)

            # 1) 真实训练主链路 -> 自动登记模型版本
            ts = TrainingService()
            train_res = ts.train_model('bolt', node_id=str(sensor_id), force_retrain=True)
            assert train_res['status'] == 'success', train_res

            registry = ModelRegistryService()
            active = registry.get_active_version('bolt', str(sensor_id))
            assert active is not None
            assert active['status'] == 'active'
            assert active['sample_count'] and active['sample_count'] > 0
            assert active['baseline_stats'].get('mean') is not None
            first_version = active['version']

            # 2) 真实预测主链路：明显偏低 -> 高等级 -> 入库带版本 + 自动建复核
            ps = PredictionService()
            ps.bolt_models.clear()
            low_vals = np.full(120, 250.0) + np.random.RandomState(1).randn(120) * 5
            result = ps.predict_bolt(bolt_id=str(sensor_id), data=low_vals)

            assert result['status_code'] >= 2, f"应为高等级, 实际 {result}"
            assert result['model_version'] == first_version
            assert result['prediction_id'] is not None
            assert result.get('review_task_id') is not None
            assert result['diagnosis_summary']
            assert result['diagnosis_report']['evidence']['safe_range']['side'] == 'below'

            pred_id = result['prediction_id']
            review_id = result['review_task_id']

            # 3) 提交复核结论，走状态机
            review = ReviewService()
            for tgt in (STATUS_ACKNOWLEDGED, STATUS_INSPECTING, STATUS_CONFIRMED_ANOMALY):
                r = review.submit_review(review_id, tgt, reviewer='集成测试员',
                                         field_note='现场确认松动')
                assert r['success'], r['message']
            tasks = review.list_tasks(node_id=str(sensor_id))
            matched = [t for t in tasks if t['id'] == review_id]
            assert matched and matched[0]['conclusion'] == 'true_positive'

            # 4) 回查诊断报告（已入库）
            diag_reports = DiagnosisService().get_reports(node_type='螺栓',
                                                          node_id=str(sensor_id))
            assert len(diag_reports) >= 1
            assert diag_reports[0]['summary_text']

            # 5) 历史预测版本追溯
            trace = registry.get_prediction_trace(pred_id)
            assert trace is not None
            assert trace['model_version'] == first_version
            assert trace['version_detail'] is not None
            assert trace['version_detail']['version'] == first_version
        finally:
            _unbind_db()


class TestDatabaseDowngrade:
    """数据库不可用时主预测仍返回，复核落内存，不抛致命错误"""

    def test_predict_without_db(self, tmp_path):
        _isolate_model_paths(tmp_path)
        _unbind_db()
        try:
            from app.services.prediction_service import PredictionService
            from app.services.review_service import ReviewService

            ps = PredictionService()
            ps.bolt_models.clear()
            low_vals = np.full(120, 240.0) + np.random.RandomState(2).randn(120) * 4
            result = ps.predict_bolt(bolt_id='7777', data=low_vals)

            assert result['status'] is not None
            assert result['status_code'] >= 2
            assert result['prediction_id'] is None       # 无DB时入库返回 None
            assert result.get('review_task_id') is not None  # 高等级仍建复核(内存)
            mem_tasks = ReviewService().list_tasks(node_id='7777')
            assert len(mem_tasks) >= 1
        finally:
            _unbind_db()


class TestVersionRollbackNoCrossTalk:
    """版本回退后历史记录不串账：老预测仍指向当时版本，回退只改当前生效版本"""

    def test_rollback_keeps_history(self, tmp_path):
        _isolate_model_paths(tmp_path)
        engine = _bind_memory_db()
        try:
            from app.services.training_service import TrainingService
            from app.services.prediction_service import PredictionService
            from app.services.model_registry_service import ModelRegistryService

            sensor_id = 2002
            rng = np.random.RandomState(3)
            _seed_bolt_data(engine, sensor_id, 600 + rng.randn(160) * 12)

            ts = TrainingService()
            ps = PredictionService()
            registry = ModelRegistryService()

            # 训练 v1 并用 v1 预测一次
            ts.train_model('bolt', node_id=str(sensor_id), force_retrain=True)
            v1 = registry.get_active_version('bolt', str(sensor_id))['version']
            ps.bolt_models.clear()
            res_v1 = ps.predict_bolt(bolt_id=str(sensor_id), data=np.full(120, 250.0))
            pred_v1 = res_v1['prediction_id']
            assert res_v1['model_version'] == v1

            # 再训练 v2 并用 v2 预测一次
            ts.train_model('bolt', node_id=str(sensor_id), force_retrain=True)
            v2 = registry.get_active_version('bolt', str(sensor_id))['version']
            assert v2 != v1
            ps.bolt_models.clear()
            res_v2 = ps.predict_bolt(bolt_id=str(sensor_id), data=np.full(120, 250.0))
            pred_v2 = res_v2['prediction_id']
            assert res_v2['model_version'] == v2

            # 回退到 v1（不恢复文件，避免依赖磁盘快照差异）
            back = registry.set_active_version('bolt', str(sensor_id), v1,
                                               restore_file=False)
            assert back['version'] == v1
            assert back['status'] == 'active'

            # 生效版本唯一
            all_versions = registry.get_all_versions('bolt', str(sensor_id))
            actives = [v for v in all_versions if v['status'] == 'active']
            assert len(actives) == 1 and actives[0]['version'] == v1

            # 历史预测不串账
            t1 = registry.get_prediction_trace(pred_v1)
            t2 = registry.get_prediction_trace(pred_v2)
            assert t1['model_version'] == v1
            assert t2['model_version'] == v2
        finally:
            _unbind_db()


class TestBatchNoMissedReview:
    """批量预测下高等级结果不漏建复核任务"""

    def test_batch_review_not_missed(self, tmp_path):
        _isolate_model_paths(tmp_path)
        engine = _bind_memory_db()
        try:
            from app.services.prediction_service import PredictionService
            from app.services.review_service import ReviewService

            ps = PredictionService()
            review = ReviewService()

            nodes = {
                '3001': np.full(120, 250.0),   # 低 -> 高等级
                '3002': np.full(120, 600.0),   # 正常
                '3003': np.full(120, 1300.0),  # 高 -> 高等级
                '3004': np.full(120, 610.0),   # 正常
                '3005': np.full(120, 200.0),   # 低 -> 高等级
            }
            expected_high = 0
            for nid, vals in nodes.items():
                ps.bolt_models.clear()
                r = ps.predict_bolt(bolt_id=nid, data=vals)
                if r['status_code'] >= 2:
                    expected_high += 1
                    assert r.get('review_task_id') is not None, f"{nid} 漏建复核任务"

            assert expected_high == 3, f"预期3个高等级, 实际 {expected_high}"

            all_review = review.list_tasks(limit=100)
            batch_tasks = [t for t in all_review if t['node_id'] in nodes]
            assert len(batch_tasks) == expected_high
        finally:
            _unbind_db()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
