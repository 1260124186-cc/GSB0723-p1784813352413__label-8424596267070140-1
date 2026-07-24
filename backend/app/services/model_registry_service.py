"""
模型注册中心服务模块

将“一次性训练脚本”升级为可登记、可追溯、可切换、可回退的模型版本管理。

主要功能:
1. 训练完成后自动登记模型版本（螺栓/法兰面通用）
   记录：模型类型、节点类型、节点ID、训练时间、训练数据范围、样本量、
   关键训练参数、主要评估指标、模型文件路径、基线统计、当前状态
2. 同一节点允许多个历史版本，区分阶段：
   experiment(实验) / candidate(候选) / production(正式) / archived / rolled_back(已回退)
3. 查询某次预测实际使用的模型版本（生效版本）
4. 支持把某个历史版本重新设为当前生效版本（回退/切换）

设计说明:
- 版本号与模型文件快照复用 app/core/model_version.py 的 ModelVersionManager。
- 版本元数据登记进 sci_model_registry 表（数据库不可用时降级到内存缓存，
  API 不受影响）。
- 生效版本回退时，同步调用文件版本管理器把历史模型文件恢复为当前文件。

使用示例:
    from app.services.model_registry_service import ModelRegistryService

    registry = ModelRegistryService()
    registry.register_version(
        model_type='bolt', node_id='1001',
        model_file='./trained_models/bolt_lstm_1001.pt',
        metrics={'val_acc': 0.93}, sample_count=1200)
"""

import json
from datetime import datetime
from typing import Dict, List, Optional, Any

from loguru import logger

from app.utils.config import config
from app.core.model_version import version_manager


# 版本阶段
STAGE_EXPERIMENT = 'experiment'
STAGE_CANDIDATE = 'candidate'
STAGE_PRODUCTION = 'production'
STAGE_ARCHIVED = 'archived'
STAGE_ROLLED_BACK = 'rolled_back'

VALID_STAGES = {
    STAGE_EXPERIMENT, STAGE_CANDIDATE, STAGE_PRODUCTION,
    STAGE_ARCHIVED, STAGE_ROLLED_BACK
}


def build_model_id(model_type: str, node_id: str) -> str:
    """根据模型类型与节点ID构造统一的模型标识"""
    return f"{model_type}_{node_id}"


class ModelRegistryService:
    """
    模型注册中心服务类

    Attributes:
        cfg: model_registry 配置
        version_manager: 文件版本管理器（复用现有核心组件）
        _memory_store: 数据库不可用时的内存降级存储
    """

    # 内存降级存储在类级别共享，保证进程内一致
    _memory_store: Dict[str, List[Dict[str, Any]]] = {}

    def __init__(self):
        self.cfg = config.get('model_registry', {}) or {}
        self.default_stage = self.cfg.get('default_stage', STAGE_CANDIDATE)
        self.auto_activate = self.cfg.get('auto_activate', True)
        self.version_manager = version_manager
        logger.info("模型注册中心服务初始化完成")

    # ==================== 登记 ====================

    def register_version(
        self,
        model_type: str,
        node_id: str,
        model_file: str,
        metrics: Optional[Dict[str, float]] = None,
        train_params: Optional[Dict[str, Any]] = None,
        sample_count: Optional[int] = None,
        data_start: Optional[datetime] = None,
        data_end: Optional[datetime] = None,
        baseline_stats: Optional[Dict[str, Any]] = None,
        stage: Optional[str] = None,
        description: str = ""
    ) -> Dict[str, Any]:
        """
        登记一个新的模型版本

        Returns:
            Dict: 登记的版本信息
        """
        model_id = build_model_id(model_type, node_id)
        node_type = '螺栓' if model_type == 'bolt' else '法兰面'
        stage = stage or self.default_stage
        if stage not in VALID_STAGES:
            stage = self.default_stage

        # 复用文件版本管理器：生成版本号 + 快照模型文件
        version = None
        file_path = model_file
        file_hash = ""
        try:
            mv = self.version_manager.save_version(
                model_file=model_file,
                model_id=model_id,
                model_type=model_type,
                metrics=metrics or {},
                training_config=train_params or {},
                description=description
            )
            version = mv.version
            file_path = mv.file_path
            file_hash = mv.file_hash
        except Exception as e:
            logger.warning(f"文件版本快照失败（继续登记元数据）: {e}")
            version = self._next_version_fallback(model_id)

        # 是否设为生效版本：首个版本或配置 auto_activate 时
        existing = self.get_all_versions(model_type, node_id)
        is_first = len(existing) == 0
        activate = self.auto_activate or is_first
        record = {
            'model_id': model_id,
            'model_type': model_type,
            'node_type': node_type,
            'node_id': str(node_id),
            'version': version,
            'stage': STAGE_PRODUCTION if activate else stage,
            'trained_at': (datetime.now()).isoformat(),
            'data_start': data_start.isoformat() if isinstance(data_start, datetime) else data_start,
            'data_end': data_end.isoformat() if isinstance(data_end, datetime) else data_end,
            'sample_count': sample_count,
            'train_params': train_params or {},
            'metrics': metrics or {},
            'baseline_stats': baseline_stats or {},
            'file_path': file_path,
            'file_hash': file_hash,
            'status': 'active' if activate else 'inactive',
            'description': description,
        }

        self._persist_record(record, activate)
        logger.info(f"模型版本已登记: {model_id} {version} stage={record['stage']} "
                    f"active={activate}")
        return record

    def _next_version_fallback(self, model_id: str) -> str:
        """文件版本管理不可用时的版本号回退生成"""
        existing = self._memory_store.get(model_id, [])
        return f"v1.0.{len(existing)}"

    def _persist_record(self, record: Dict[str, Any], activate: bool) -> None:
        """将版本记录写入数据库；失败时降级到内存"""
        try:
            from app.utils.database import get_db, ModelRegistry
            with get_db() as db:
                if db is None:
                    raise RuntimeError("数据库不可用")
                if activate:
                    # 将同模型其它版本置为 inactive
                    db.query(ModelRegistry).filter(
                        ModelRegistry.model_id == record['model_id'],
                        ModelRegistry.status == 'active'
                    ).update({
                        ModelRegistry.status: 'inactive',
                        ModelRegistry.stage: STAGE_ARCHIVED
                    })
                row = ModelRegistry(
                    model_id=record['model_id'],
                    model_type=record['model_type'],
                    node_type=record['node_type'],
                    node_id=record['node_id'],
                    version=record['version'],
                    stage=record['stage'],
                    trained_at=datetime.now(),
                    data_start=_parse_dt(record['data_start']),
                    data_end=_parse_dt(record['data_end']),
                    sample_count=record['sample_count'],
                    train_params=json.dumps(record['train_params'], ensure_ascii=False),
                    metrics=json.dumps(record['metrics'], ensure_ascii=False),
                    baseline_stats=json.dumps(record['baseline_stats'], ensure_ascii=False),
                    file_path=record['file_path'],
                    file_hash=record['file_hash'],
                    status=record['status'],
                    description=record['description'],
                    create_time=datetime.now()
                )
                db.add(row)
                db.commit()
                return
        except Exception as e:
            logger.warning(f"模型版本入库失败（降级到内存）: {e}")

        # 内存降级
        store = self._memory_store.setdefault(record['model_id'], [])
        if activate:
            for r in store:
                if r['status'] == 'active':
                    r['status'] = 'inactive'
                    r['stage'] = STAGE_ARCHIVED
        store.append(dict(record))

    # ==================== 查询 ====================

    def get_all_versions(self, model_type: str, node_id: str) -> List[Dict[str, Any]]:
        """获取某节点的所有历史版本"""
        model_id = build_model_id(model_type, node_id)
        try:
            from app.utils.database import get_db, ModelRegistry
            with get_db() as db:
                if db is None:
                    raise RuntimeError("数据库不可用")
                rows = db.query(ModelRegistry).filter(
                    ModelRegistry.model_id == model_id
                ).order_by(ModelRegistry.create_time.asc()).all()
                return [self._row_to_dict(r) for r in rows]
        except Exception as e:
            logger.warning(f"查询模型版本失败（降级到内存）: {e}")
            return [dict(r) for r in self._memory_store.get(model_id, [])]

    def get_active_version(self, model_type: str, node_id: str) -> Optional[Dict[str, Any]]:
        """
        获取当前生效版本（即某次预测实际使用的版本）

        Returns:
            Dict or None
        """
        versions = self.get_all_versions(model_type, node_id)
        for v in versions:
            if v.get('status') == 'active':
                return v
        # 无显式active时返回最新
        return versions[-1] if versions else None

    def get_prediction_trace(self, prediction_id: int) -> Optional[Dict[str, Any]]:
        """
        追溯历史某次预测实际使用的模型版本

        从 sci_abnormal_prediction 读取该次预测记录的 model_id/model_version，
        并回连模型注册表补全该版本的训练信息（阶段、训练时间、指标等）。

        Args:
            prediction_id: 预测入库记录ID

        Returns:
            Dict: {prediction_id, node_type, node_id, pw_type, confidence,
                   risk_score, model_id, model_version, prediction_time,
                   version_detail} ，找不到返回 None
        """
        try:
            from app.utils.database import get_db, AbnormalPrediction, ModelRegistry
            with get_db() as db:
                if db is None:
                    logger.warning("数据库不可用，无法追溯预测版本")
                    return None
                pred = db.query(AbnormalPrediction).filter(
                    AbnormalPrediction.id == prediction_id
                ).first()
                if pred is None:
                    return None

                node_id = str(pred.bolt_id) if pred.bolt_id is not None else pred.flm_id
                trace = {
                    'prediction_id': pred.id,
                    'node_type': pred.node_type,
                    'node_id': node_id,
                    'pw_type': pred.pw_type,
                    'confidence': pred.confidence,
                    'risk_score': pred.risk_score,
                    'model_id': pred.model_id,
                    'model_version': pred.model_version,
                    'prediction_time': pred.create_time.isoformat() if pred.create_time else None,
                    'version_detail': None,
                }

                # 回连模型注册表，补全该版本训练信息
                if pred.model_id and pred.model_version:
                    reg = db.query(ModelRegistry).filter(
                        ModelRegistry.model_id == pred.model_id,
                        ModelRegistry.version == pred.model_version
                    ).first()
                    if reg is not None:
                        trace['version_detail'] = self._row_to_dict(reg)
                return trace
        except Exception as e:
            logger.warning(f"追溯预测版本失败: {e}")
            return None

    def set_active_version(
        self,
        model_type: str,
        node_id: str,
        version: str,
        restore_file: bool = True
    ) -> Optional[Dict[str, Any]]:
        """
        将某个历史版本重新设为当前生效版本（回退/切换）

        Args:
            restore_file: 是否同步恢复该版本的模型文件为当前文件

        Returns:
            Dict: 切换后的生效版本，None表示失败
        """
        model_id = build_model_id(model_type, node_id)

        # 同步恢复模型文件
        if restore_file:
            try:
                self.version_manager.rollback(model_id, version)
            except Exception as e:
                logger.warning(f"回退模型文件失败（继续切换元数据）: {e}")

        # 更新数据库状态
        try:
            from app.utils.database import get_db, ModelRegistry
            with get_db() as db:
                if db is None:
                    raise RuntimeError("数据库不可用")
                target = db.query(ModelRegistry).filter(
                    ModelRegistry.model_id == model_id,
                    ModelRegistry.version == version
                ).first()
                if target is None:
                    logger.error(f"版本不存在: {model_id} {version}")
                    return None
                # 其它active置为归档
                db.query(ModelRegistry).filter(
                    ModelRegistry.model_id == model_id,
                    ModelRegistry.status == 'active'
                ).update({
                    ModelRegistry.status: 'inactive',
                    ModelRegistry.stage: STAGE_ARCHIVED
                })
                target.status = 'active'
                target.stage = STAGE_PRODUCTION
                db.commit()
                return self._row_to_dict(target)
        except Exception as e:
            logger.warning(f"切换生效版本入库失败（降级到内存）: {e}")

        # 内存降级
        store = self._memory_store.get(model_id, [])
        found = None
        for r in store:
            if r['version'] == version:
                found = r
            elif r['status'] == 'active':
                r['status'] = 'inactive'
                r['stage'] = STAGE_ARCHIVED
        if found:
            found['status'] = 'active'
            found['stage'] = STAGE_PRODUCTION
            return dict(found)
        return None

    def update_stage(
        self,
        model_type: str,
        node_id: str,
        version: str,
        stage: str
    ) -> Optional[Dict[str, Any]]:
        """更新某版本的阶段标记（不改变生效状态）"""
        if stage not in VALID_STAGES:
            raise ValueError(f"非法阶段: {stage}")
        model_id = build_model_id(model_type, node_id)
        try:
            from app.utils.database import get_db, ModelRegistry
            with get_db() as db:
                if db is None:
                    raise RuntimeError("数据库不可用")
                target = db.query(ModelRegistry).filter(
                    ModelRegistry.model_id == model_id,
                    ModelRegistry.version == version
                ).first()
                if target is None:
                    return None
                target.stage = stage
                db.commit()
                return self._row_to_dict(target)
        except Exception as e:
            logger.warning(f"更新版本阶段失败（降级到内存）: {e}")
        store = self._memory_store.get(model_id, [])
        for r in store:
            if r['version'] == version:
                r['stage'] = stage
                return dict(r)
        return None

    @staticmethod
    def _row_to_dict(r) -> Dict[str, Any]:
        """ORM记录转字典，解析JSON字段"""
        def _load(s):
            try:
                return json.loads(s) if s else {}
            except Exception:
                return {}
        return {
            'id': r.id,
            'model_id': r.model_id,
            'model_type': r.model_type,
            'node_type': r.node_type,
            'node_id': r.node_id,
            'version': r.version,
            'stage': r.stage,
            'trained_at': r.trained_at.isoformat() if r.trained_at else None,
            'data_start': r.data_start.isoformat() if r.data_start else None,
            'data_end': r.data_end.isoformat() if r.data_end else None,
            'sample_count': r.sample_count,
            'train_params': _load(r.train_params),
            'metrics': _load(r.metrics),
            'baseline_stats': _load(r.baseline_stats),
            'file_path': r.file_path,
            'file_hash': r.file_hash,
            'status': r.status,
            'description': r.description,
            'create_time': r.create_time.isoformat() if r.create_time else None,
        }


def _parse_dt(value: Any) -> Optional[datetime]:
    """将ISO字符串或datetime解析为datetime"""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(value)
    except Exception:
        return None
