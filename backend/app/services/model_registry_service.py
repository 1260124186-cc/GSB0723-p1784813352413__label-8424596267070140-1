"""
模型注册中心服务模块

提供模型版本登记、管理、切换和回退功能。

主要功能:
1. 训练完成后自动登记模型版本
2. 管理模型版本状态（实验/候选/正式/已回退）
3. 支持版本切换和回退
4. 查询预测使用的模型版本

使用示例:
    from app.services.model_registry_service import ModelRegistryService

    service = ModelRegistryService()
    service.register_model(...)
"""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from loguru import logger

from app.utils.config import config
from app.utils.database import get_db, ModelRegistry


class ModelRegistryService:
    """
    模型注册中心服务类

    管理模型版本的全生命周期，包括登记、发布、切换、回退。
    """

    def __init__(self):
        self.config = config.get('model_registry', {})
        self.version_prefix = self.config.get('version_prefix', {
            'bolt': 'bolt_v',
            'flange': 'flange_v'
        })
        logger.info("模型注册中心服务初始化完成")

    def register_model(
        self,
        model_type: str,
        node_id: str,
        file_path: str,
        metrics: Dict[str, float],
        training_params: Dict[str, Any],
        sample_count: int,
        version: Optional[str] = None,
        train_start_time: Optional[datetime] = None,
        train_end_time: Optional[datetime] = None,
        trained_by: str = 'manual',
        description: str = '',
        baseline_stats: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        登记新训练的模型版本

        Args:
            model_type: 模型类型 (bolt/flange)
            node_id: 节点ID
            file_path: 模型文件路径
            metrics: 评估指标
            training_params: 训练参数
            sample_count: 样本量
            version: 预生成的版本号，为None则自动生成
            train_start_time: 训练数据开始时间
            train_end_time: 训练数据结束时间
            trained_by: 训练触发方
            description: 描述
            baseline_stats: 基线统计数据

        Returns:
            Dict: 登记结果
        """
        try:
            prefix = self.version_prefix.get(model_type, f"{model_type}_v")
            if version is None:
                version = self._generate_version(model_type, node_id, prefix)
            file_hash = self._compute_file_hash(file_path)

            registry_entry = ModelRegistry(
                model_type=model_type,
                node_type=model_type,
                node_id=node_id,
                version=version,
                status='experiment',
                trained_at=datetime.now(),
                train_start_time=train_start_time,
                train_end_time=train_end_time,
                sample_count=sample_count,
                training_params=json.dumps(training_params, ensure_ascii=False, default=str),
                metrics=json.dumps(metrics, ensure_ascii=False),
                baseline_stats=json.dumps(baseline_stats, ensure_ascii=False) if baseline_stats else None,
                file_path=file_path,
                file_hash=file_hash,
                trained_by=trained_by,
                description=description,
                is_current=False
            )

            with get_db() as db:
                if db is None:
                    logger.warning("数据库不可用，模型登记跳过")
                    return {'status': 'skipped', 'version': version}

                db.add(registry_entry)
                db.flush()

                auto_promote = self.config.get('auto_activate_best', True)
                if auto_promote:
                    self._check_and_promote(db, model_type, node_id, registry_entry, metrics)

                db.commit()

                result = {
                    'status': 'success',
                    'version': version,
                    'model_id': registry_entry.id,
                    'is_current': registry_entry.is_current,
                    'entry_status': registry_entry.status
                }

                logger.info(f"模型版本登记成功: {model_type}/{node_id}/{version}")
                return result

        except Exception as e:
            logger.error(f"模型登记失败: {e}")
            return {'status': 'failed', 'error': str(e)}

    def get_active_version(self, model_type: str, node_id: str) -> Optional[Dict[str, Any]]:
        """
        获取当前生效的模型版本

        Args:
            model_type: 模型类型
            node_id: 节点ID

        Returns:
            Optional[Dict]: 当前生效版本信息
        """
        try:
            with get_db() as db:
                if db is None:
                    return None

                entry = db.query(ModelRegistry).filter(
                    ModelRegistry.model_type == model_type,
                    ModelRegistry.node_id == node_id,
                    ModelRegistry.is_current == True
                ).first()

                if entry:
                    return self._entry_to_dict(entry)
                return None
        except Exception as e:
            logger.error(f"获取当前版本失败: {e}")
            return None

    def list_versions(
        self,
        model_type: Optional[str] = None,
        node_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """
        查询模型版本列表

        Args:
            model_type: 模型类型过滤
            node_id: 节点ID过滤
            status: 状态过滤
            limit: 返回数量限制

        Returns:
            List[Dict]: 版本列表
        """
        try:
            with get_db() as db:
                if db is None:
                    return []

                query = db.query(ModelRegistry)

                if model_type:
                    query = query.filter(ModelRegistry.model_type == model_type)
                if node_id:
                    query = query.filter(ModelRegistry.node_id == node_id)
                if status:
                    query = query.filter(ModelRegistry.status == status)

                query = query.order_by(ModelRegistry.trained_at.desc()).limit(limit)
                entries = query.all()

                return [self._entry_to_dict(e) for e in entries]
        except Exception as e:
            logger.error(f"查询版本列表失败: {e}")
            return []

    def activate_version(self, model_type: str, node_id: str, version: str) -> Dict[str, Any]:
        """
        激活指定版本为当前生效版本

        Args:
            model_type: 模型类型
            node_id: 节点ID
            version: 版本号

        Returns:
            Dict: 操作结果
        """
        try:
            with get_db() as db:
                if db is None:
                    return {'status': 'failed', 'error': '数据库不可用'}

                target = db.query(ModelRegistry).filter(
                    ModelRegistry.model_type == model_type,
                    ModelRegistry.node_id == node_id,
                    ModelRegistry.version == version
                ).first()

                if not target:
                    return {'status': 'failed', 'error': f'版本 {version} 不存在'}

                current = db.query(ModelRegistry).filter(
                    ModelRegistry.model_type == model_type,
                    ModelRegistry.node_id == node_id,
                    ModelRegistry.is_current == True
                ).first()

                if current:
                    current.is_current = False
                    current.status = 'rolled_back' if current.status == 'active' else current.status

                target.is_current = True
                target.status = 'active'

                db.commit()

                logger.info(f"模型版本切换: {model_type}/{node_id} -> {version}")
                return {
                    'status': 'success',
                    'activated_version': version,
                    'previous_version': current.version if current else None
                }

        except Exception as e:
            logger.error(f"激活版本失败: {e}")
            return {'status': 'failed', 'error': str(e)}

    def rollback_to_version(self, model_type: str, node_id: str, version: str) -> Dict[str, Any]:
        """
        回退到指定历史版本

        Args:
            model_type: 模型类型
            node_id: 节点ID
            version: 目标版本号

        Returns:
            Dict: 回退结果
        """
        result = self.activate_version(model_type, node_id, version)
        if result['status'] == 'success':
            result['rollback'] = True
            logger.info(f"模型回退: {model_type}/{node_id} -> {version}")
        return result

    def promote_version(self, model_type: str, node_id: str, version: str, target_status: str = 'candidate') -> Dict[str, Any]:
        """
        提升版本状态（实验 -> 候选 -> 正式）

        Args:
            model_type: 模型类型
            node_id: 节点ID
            version: 版本号
            target_status: 目标状态

        Returns:
            Dict: 操作结果
        """
        valid_statuses = ['experiment', 'candidate', 'active']
        if target_status not in valid_statuses:
            return {'status': 'failed', 'error': f'无效状态: {target_status}'}

        try:
            with get_db() as db:
                if db is None:
                    return {'status': 'failed', 'error': '数据库不可用'}

                entry = db.query(ModelRegistry).filter(
                    ModelRegistry.model_type == model_type,
                    ModelRegistry.node_id == node_id,
                    ModelRegistry.version == version
                ).first()

                if not entry:
                    return {'status': 'failed', 'error': '版本不存在'}

                entry.status = target_status
                db.commit()

                return {'status': 'success', 'version': version, 'new_status': target_status}

        except Exception as e:
            logger.error(f"提升版本失败: {e}")
            return {'status': 'failed', 'error': str(e)}

    def get_version_by_id(self, version_id: int) -> Optional[Dict[str, Any]]:
        """
        根据ID获取版本详情
        """
        try:
            with get_db() as db:
                if db is None:
                    return None
                entry = db.query(ModelRegistry).filter(ModelRegistry.id == version_id).first()
                return self._entry_to_dict(entry) if entry else None
        except Exception as e:
            logger.error(f"获取版本详情失败: {e}")
            return None

    def get_prediction_model_info(self, model_type: str, node_id: str) -> Dict[str, Any]:
        """
        获取预测时应使用的模型信息

        Returns:
            Dict: 包含版本、文件路径、基线统计等
        """
        active = self.get_active_version(model_type, node_id)
        if active:
            return {
                'version': active['version'],
                'version_id': active['id'],
                'file_path': active['file_path'],
                'baseline_stats': json.loads(active['baseline_stats']) if active.get('baseline_stats') else None,
                'metrics': json.loads(active['metrics']) if active.get('metrics') else None
            }

        return {
            'version': None,
            'version_id': None,
            'file_path': None,
            'baseline_stats': None,
            'metrics': None
        }

    def _generate_version(self, model_type: str, node_id: str, prefix: str) -> str:
        """生成版本号"""
        import random
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        rand = random.randint(10, 99)
        return f"{prefix}{timestamp}_{rand}"

    def _compute_file_hash(self, file_path: str) -> str:
        """计算文件哈希"""
        try:
            path = Path(file_path)
            if not path.exists():
                return ''
            with open(path, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()
        except Exception:
            return ''

    def _check_and_promote(
        self,
        db,
        model_type: str,
        node_id: str,
        new_entry: ModelRegistry,
        new_metrics: Dict[str, float]
    ) -> None:
        """检查是否需要自动提升新版本"""
        current = db.query(ModelRegistry).filter(
            ModelRegistry.model_type == model_type,
            ModelRegistry.node_id == node_id,
            ModelRegistry.is_current == True
        ).first()

        if not current:
            new_entry.status = 'active'
            new_entry.is_current = True
            return

        threshold = self.config.get('promotion_threshold', {}).get('accuracy_improvement', 0.02)
        current_metrics = json.loads(current.metrics) if current.metrics else {}

        new_acc = new_metrics.get('val_acc', new_metrics.get('accuracy', 0))
        current_acc = current_metrics.get('val_acc', current_metrics.get('accuracy', 0))

        if new_acc > current_acc + threshold:
            new_entry.status = 'candidate'
            new_entry.is_current = False
            current.status = 'rolled_back'
            current.is_current = False
            new_entry.is_current = True
            new_entry.status = 'active'

    def _entry_to_dict(self, entry: ModelRegistry) -> Dict[str, Any]:
        """将ORM对象转为字典"""
        return {
            'id': entry.id,
            'model_type': entry.model_type,
            'node_type': entry.node_type,
            'node_id': entry.node_id,
            'version': entry.version,
            'status': entry.status,
            'trained_at': entry.trained_at.isoformat() if entry.trained_at else None,
            'train_start_time': entry.train_start_time.isoformat() if entry.train_start_time else None,
            'train_end_time': entry.train_end_time.isoformat() if entry.train_end_time else None,
            'sample_count': entry.sample_count,
            'training_params': json.loads(entry.training_params) if entry.training_params else None,
            'metrics': entry.metrics,
            'baseline_stats': entry.baseline_stats,
            'file_path': entry.file_path,
            'file_hash': entry.file_hash,
            'trained_by': entry.trained_by,
            'description': entry.description,
            'is_current': entry.is_current,
            'created_at': entry.created_at.isoformat() if entry.created_at else None
        }
