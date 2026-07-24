"""
模型注册中心服务模块

提供模型版本的登记、查询、发布、回退等全生命周期管理能力。
训练完成后自动登记版本，预测时可查询当前生效版本，支持历史版本回退。

使用示例:
    from app.services.model_registry_service import ModelRegistryService

    svc = ModelRegistryService()
    record = svc.register(model_type='bolt', node_id='B001', file_path='/path/to/model.pt',
                          metrics={'val_acc': 0.95}, sample_count=1000, ...)
    active = svc.get_active_version('bolt', 'B001')
    svc.activate(record.id)
    svc.rollback('bolt', 'B001', target_version_id=123)
"""

import hashlib
import os
from datetime import datetime
from typing import Dict, List, Optional, Any

from loguru import logger
from sqlalchemy import and_

from app.utils.config import config
from app.utils.database import (
    get_db, ModelRegistry, db_manager
)


class ModelRegistryService:
    """
    模型注册中心服务

    管理 bolt/flange 模型的版本登记、状态流转、查询和回退。
    当数据库不可用时，所有方法优雅降级，返回 None / 空列表而不抛出异常。
    """

    VALID_STATUSES = {'experiment', 'candidate', 'active', 'rolled_back', 'archived'}

    def __init__(self):
        self.enabled = config.get('model_registry.enabled', True)
        self.auto_promote = config.get('model_version.auto_promote_on_train', True)
        self.default_status = config.get('model_version.default_status', 'candidate')
        self.old_active_status = config.get('model_registry.old_active_status', 'rolled_back')

    @staticmethod
    def _calc_file_hash(file_path: str) -> Optional[str]:
        if not file_path or not os.path.exists(file_path):
            return None
        h = hashlib.md5()
        try:
            with open(file_path, 'rb') as f:
                for chunk in iter(lambda: f.read(8192), b''):
                    h.update(chunk)
            return h.hexdigest()
        except Exception as e:
            logger.warning(f"计算文件哈希失败: {e}")
            return None

    def _next_version(self, session, model_type: str, node_id: str) -> str:
        records = (
            session.query(ModelRegistry)
            .filter(and_(ModelRegistry.model_type == model_type,
                         ModelRegistry.node_id == node_id))
            .order_by(ModelRegistry.id.desc())
            .all()
        )
        if not records:
            return 'v1.0.0'
        latest = records[0].version or 'v0.0.0'
        parts = latest.lstrip('v').split('.')
        try:
            major, minor, patch = int(parts[0]), int(parts[1]), int(parts[2])
        except (ValueError, IndexError):
            major, minor, patch = 1, 0, 0
        patch += 1
        return f'v{major}.{minor}.{patch}'

    def peek_next_version(self, model_type: str, node_id: str) -> str:
        """
        查询下一个版本号（不插入记录）。
        训练服务先用它确定版本化文件路径，保存后再调用 register。
        """
        if not db_manager.is_connected():
            return 'v1.0.0'
        with get_db() as db:
            if db is None:
                return 'v1.0.0'
            return self._next_version(db, model_type, node_id)

    def register(
        self,
        model_type: str,
        node_id: str,
        file_path: str,
        metrics: Optional[Dict[str, float]] = None,
        sample_count: Optional[int] = None,
        training_params: Optional[Dict[str, Any]] = None,
        data_start: Optional[datetime] = None,
        data_end: Optional[datetime] = None,
        baseline_stats: Optional[Dict[str, Any]] = None,
        trained_by: Optional[str] = None,
        notes: Optional[str] = None,
        status: Optional[str] = None,
        promote: Optional[bool] = None,
        version: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled or not db_manager.is_connected():
            logger.info(f"模型注册中心不可用，跳过登记: {model_type}/{node_id}")
            return None

        if model_type not in ('bolt', 'flange'):
            raise ValueError(f"未知模型类型: {model_type}")

        initial_status = status or self.default_status
        if initial_status not in self.VALID_STATUSES:
            initial_status = 'candidate'

        do_promote = self.auto_promote if promote is None else promote
        file_hash = self._calc_file_hash(file_path)

        try:
            with get_db() as db:
                if db is None:
                    return None

                version = version or self._next_version(db, model_type, node_id)

                record = ModelRegistry(
                    model_type=model_type,
                    node_type=model_type,
                    node_id=str(node_id),
                    version=version,
                    status='active' if do_promote else initial_status,
                    trained_at=datetime.now(),
                    trained_by=trained_by,
                    data_start=data_start,
                    data_end=data_end,
                    sample_count=sample_count,
                    training_params=training_params or {},
                    metrics=metrics or {},
                    file_path=file_path,
                    file_hash=file_hash,
                    baseline_stats=baseline_stats or {},
                    notes=notes,
                    created_at=datetime.now(),
                    updated_at=datetime.now(),
                )

                if do_promote:
                    self._deactivate_others(db, model_type, node_id, new_status=self.old_active_status)

                db.add(record)
                db.flush()
                result = self._to_dict(record)
                logger.info(f"模型版本已登记: {model_type}/{node_id} {version} id={record.id}")
            # 事务提交后失效缓存（新训练自动promote时预测需加载新模型）
            if do_promote:
                self._invalidate_prediction_cache(model_type, node_id)
            return result
        except Exception as e:
            logger.error(f"登记模型版本失败: {e}")
            return None

    def _deactivate_others(self, session, model_type: str, node_id: str,
                           new_status: str = 'rolled_back') -> int:
        count = 0
        others = (
            session.query(ModelRegistry)
            .filter(and_(
                ModelRegistry.model_type == model_type,
                ModelRegistry.node_id == node_id,
                ModelRegistry.status == 'active',
            ))
            .all()
        )
        for r in others:
            r.status = new_status
            r.updated_at = datetime.now()
            count += 1
        return count

    @staticmethod
    def _invalidate_prediction_cache(model_type: Optional[str], node_id: Optional[str]) -> None:
        """失效预测服务的模型缓存，确保下次预测加载新版本"""
        try:
            from app.services.prediction_service import invalidate_prediction_cache
            invalidate_prediction_cache(model_type, node_id)
        except Exception as e:
            logger.debug(f"失效预测缓存失败（不影响激活）: {e}")

    def activate(self, version_id: int) -> Optional[Dict[str, Any]]:
        """
        将指定版本设为当前正式生效版本，同节点其他 active 自动变为 rolled_back。
        """
        result = None
        with get_db() as db:
            if db is None:
                return None
            record = db.query(ModelRegistry).filter(ModelRegistry.id == version_id).first()
            if record is None:
                return None
            self._deactivate_others(db, record.model_type, record.node_id,
                                    new_status=self.old_active_status)
            record.status = 'active'
            record.updated_at = datetime.now()
            db.flush()
            result = self._to_dict(record)
        self._invalidate_prediction_cache(
            result.get('model_type') if result else None,
            result.get('node_id') if result else None)
        return result

    def rollback(self, model_type: str, node_id: str,
                 target_version_id: Optional[int] = None,
                 target_version: Optional[str] = None) -> Optional[Dict[str, Any]]:
        result = None
        with get_db() as db:
            if db is None:
                return None
            query = db.query(ModelRegistry).filter(and_(
                ModelRegistry.model_type == model_type,
                ModelRegistry.node_id == node_id,
            ))
            if target_version_id is not None:
                target = query.filter(ModelRegistry.id == target_version_id).first()
            elif target_version is not None:
                target = query.filter(ModelRegistry.version == target_version).first()
            else:
                return None
            if target is None:
                return None
            self._deactivate_others(db, model_type, node_id, new_status='rolled_back')
            target.status = 'active'
            target.notes = (target.notes or '') + f' | 回退@{datetime.now().isoformat()}'
            target.updated_at = datetime.now()
            db.flush()
            result = self._to_dict(target)
        self._invalidate_prediction_cache(model_type, node_id)
        return result

    def update_status(self, version_id: int, new_status: str,
                      notes: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if new_status not in self.VALID_STATUSES:
            raise ValueError(f"非法状态: {new_status}")
        with get_db() as db:
            if db is None:
                return None
            record = db.query(ModelRegistry).filter(ModelRegistry.id == version_id).first()
            if record is None:
                return None
            record.status = new_status
            if notes:
                record.notes = (record.notes or '') + f' | {notes}'
            record.updated_at = datetime.now()
            db.flush()
            return self._to_dict(record)

    def get_active_version(self, model_type: str, node_id: str) -> Optional[Dict[str, Any]]:
        with get_db() as db:
            if db is None:
                return None
            record = (
                db.query(ModelRegistry)
                .filter(and_(
                    ModelRegistry.model_type == model_type,
                    ModelRegistry.node_id == node_id,
                    ModelRegistry.status == 'active',
                ))
                .order_by(ModelRegistry.id.desc())
                .first()
            )
            if record is None:
                record = (
                    db.query(ModelRegistry)
                    .filter(and_(
                        ModelRegistry.model_type == model_type,
                        ModelRegistry.node_id == node_id,
                    ))
                    .order_by(ModelRegistry.id.desc())
                    .first()
                )
            return self._to_dict(record) if record else None

    def get_version_by_id(self, version_id: int) -> Optional[Dict[str, Any]]:
        with get_db() as db:
            if db is None:
                return None
            record = db.query(ModelRegistry).filter(ModelRegistry.id == version_id).first()
            return self._to_dict(record) if record else None

    def list_versions(
        self,
        model_type: Optional[str] = None,
        node_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        with get_db() as db:
            if db is None:
                return []
            query = db.query(ModelRegistry)
            if model_type:
                query = query.filter(ModelRegistry.model_type == model_type)
            if node_id:
                query = query.filter(ModelRegistry.node_id == str(node_id))
            if status:
                query = query.filter(ModelRegistry.status == status)
            records = (
                query.order_by(ModelRegistry.id.desc())
                .offset(offset).limit(limit).all()
            )
            return [self._to_dict(r) for r in records]

    def get_baseline(self, model_type: str, node_id: str) -> Optional[Dict[str, Any]]:
        active = self.get_active_version(model_type, node_id)
        if not active:
            return None
        return active.get('baseline_stats') or None

    @staticmethod
    def _to_dict(record: ModelRegistry) -> Dict[str, Any]:
        return {
            'id': record.id,
            'model_type': record.model_type,
            'node_type': record.node_type,
            'node_id': record.node_id,
            'version': record.version,
            'status': record.status,
            'trained_at': record.trained_at.isoformat() if record.trained_at else None,
            'trained_by': record.trained_by,
            'data_start': record.data_start.isoformat() if record.data_start else None,
            'data_end': record.data_end.isoformat() if record.data_end else None,
            'sample_count': record.sample_count,
            'training_params': record.training_params or {},
            'metrics': record.metrics or {},
            'file_path': record.file_path,
            'file_hash': record.file_hash,
            'baseline_stats': record.baseline_stats or {},
            'notes': record.notes,
            'created_at': record.created_at.isoformat() if record.created_at else None,
            'updated_at': record.updated_at.isoformat() if record.updated_at else None,
        }


model_registry_service = ModelRegistryService()
