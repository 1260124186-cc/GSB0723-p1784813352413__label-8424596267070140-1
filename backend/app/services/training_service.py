"""
模型训练服务模块

提供模型训练和管理的核心服务。

主要功能:
1. 从数据库或CSV加载训练数据
2. 数据预处理和标签生成
3. 模型训练和验证
4. 模型保存和管理

使用示例:
    from app.services.training_service import TrainingService

    service = TrainingService()
    service.train_model('bolt', 'B001')
"""

import numpy as np
import pandas as pd
import os
import shutil
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import time
from loguru import logger

from app.models.bolt_lstm import BoltLSTMModel
from app.models.flange_attention import FlangeAttentionModel
from app.services.preprocessing import DataPreprocessor
from app.services.feature_engineering import FeatureEngineer
from app.services.model_registry_service import model_registry_service
from app.utils.config import config
from app.utils.database import get_db, BoltData


class TrainingService:
    """
    模型训练服务类

    封装所有模型训练相关的业务逻辑。

    Attributes:
        preprocessor: 数据预处理器
        feature_engineer: 特征工程师
        model_save_path: 模型保存路径
    """

    def __init__(self):
        """
        初始化训练服务
        """
        self.preprocessor = DataPreprocessor()
        self.feature_engineer = FeatureEngineer()
        self.model_save_path = Path(config.get('model.save_path', './trained_models'))
        self.model_save_path.mkdir(parents=True, exist_ok=True)

        # 训练历史记录
        self.training_history: Dict[str, Dict] = {}

        logger.info("训练服务初始化完成")

    def train_model(
        self,
        model_type: str,
        node_id: Optional[str] = None,
        force_retrain: bool = False
    ) -> Dict[str, Any]:
        """
        训练模型

        Args:
            model_type: 模型类型 (bolt/flange)
            node_id: 节点ID，None则训练所有
            force_retrain: 是否强制重新训练

        Returns:
            Dict: 训练结果
        """
        logger.info(f"开始训练: type={model_type}, node_id={node_id}")
        start_time = time.time()

        try:
            if model_type == 'bolt':
                result = self._train_bolt_model(node_id, force_retrain)
            elif model_type == 'flange':
                result = self._train_flange_model(node_id, force_retrain)
            else:
                raise ValueError(f"未知模型类型: {model_type}")

            elapsed = time.time() - start_time
            result['training_time'] = elapsed

            logger.info(f"训练完成: {model_type}, 耗时: {elapsed:.2f}秒")
            return result

        except Exception as e:
            logger.error(f"训练失败: {e}")
            return {
                'status': 'failed',
                'message': str(e),
                'training_time': time.time() - start_time
            }

    def _train_bolt_model(
        self,
        bolt_id: Optional[str],
        force_retrain: bool
    ) -> Dict[str, Any]:
        """
        训练螺栓模型
        """
        if bolt_id:
            # 训练单个螺栓模型
            return self._train_single_bolt(bolt_id, force_retrain)
        else:
            # 训练所有螺栓模型
            return self._train_all_bolts(force_retrain)

    def _versioned_model_path(self, model_type: str, node_id: str, version: str) -> Path:
        """
        生成版本化模型文件路径: {save_path}/versions/{model_type}_{node_id}/{version}.pt
        每次训练产出独立文件，不会覆盖历史版本。
        """
        version_dir = self.model_save_path / 'versions' / f'{model_type}_{node_id}'
        version_dir.mkdir(parents=True, exist_ok=True)
        return version_dir / f'{version}.pt'

    def _sync_canonical_model(self, model_type: str, node_id: str,
                              versioned_path: Path) -> None:
        """
        将版本化模型文件复制到规范路径（bolt_lstm_{id}.pt / flange_attention_{id}.pt）。
        保证旧的 load_or_create 路径仍然可用，同时不影响版本文件的独立性。
        """
        try:
            if model_type == 'bolt':
                canonical = self.model_save_path / f'bolt_lstm_{node_id}.pt'
            else:
                canonical = self.model_save_path / f'flange_attention_{node_id}.pt'
            shutil.copy2(str(versioned_path), str(canonical))
        except Exception as e:
            logger.warning(f"同步规范模型路径失败（不影响版本文件）: {e}")

    def _train_single_bolt(
        self,
        bolt_id: str,
        force_retrain: bool
    ) -> Dict[str, Any]:
        """
        训练单个螺栓的模型
        """
        # 检查是否需要训练（非强制时，存在活动版本则跳过）
        if not force_retrain:
            active = model_registry_service.get_active_version('bolt', bolt_id)
            if active and active.get('file_path') and os.path.exists(active['file_path']):
                logger.info(f"螺栓模型已有活动版本 {active.get('version')}，跳过: {bolt_id}")
                return {'status': 'skipped', 'message': '模型已存在',
                        'model_version': active}

        # 获取训练数据
        data, labels, data_start, data_end = self._load_bolt_training_data(bolt_id)

        if len(data) < 100:
            logger.warning(f"训练数据不足: {bolt_id}")
            return {'status': 'failed', 'message': '训练数据不足'}

        # 预分配版本号并确定独立文件路径
        version = model_registry_service.peek_next_version('bolt', bolt_id)
        target_path = self._versioned_model_path('bolt', bolt_id, version)

        # 创建并训练模型
        model = BoltLSTMModel(bolt_id=bolt_id)

        # 计算类别权重（处理不平衡，始终为5类）
        class_weights = np.ones(5, dtype=np.float32)
        unique, counts = np.unique(labels, return_counts=True)
        total = len(labels)
        for cls, cnt in zip(unique, counts):
            if 0 <= int(cls) < 5:
                class_weights[int(cls)] = total / (len(unique) * cnt)

        # 训练
        history = model.train(
            train_data=data,
            train_labels=labels,
            class_weights=class_weights
        )

        # 保存模型到版本化路径
        model_path = model.save(path=str(target_path))

        # 计算训练数据基线统计（供漂移监控使用）
        baseline_stats = self._compute_baseline_stats(data)

        # 记录训练历史
        self.training_history[f'bolt_{bolt_id}'] = {
            'trained_at': datetime.now(),
            'samples': len(data),
            'final_val_acc': history['val_acc'][-1] if history['val_acc'] else None
        }

        metrics = {
            'train_acc': history['train_acc'][-1],
            'val_acc': history['val_acc'][-1],
            'train_loss': history['train_loss'][-1],
            'val_loss': history['val_loss'][-1]
        }

        # 登记到模型注册中心
        registry_record = model_registry_service.register(
            model_type='bolt',
            node_id=bolt_id,
            file_path=model_path if isinstance(model_path, str) else str(model_path),
            metrics=metrics,
            sample_count=len(data),
            training_params={
                'batch_size': config.get('model.training.batch_size', 32),
                'epochs': config.get('model.training.epochs', 100),
                'learning_rate': config.get('model.training.learning_rate', 0.001),
            },
            data_start=data_start,
            data_end=data_end,
            baseline_stats=baseline_stats,
            trained_by='training_service',
            notes=f'螺栓 {bolt_id} 自动训练',
            version=version,
        )

        # 同步一份到规范路径（向后兼容 load_or_create 默认路径）
        self._sync_canonical_model('bolt', bolt_id, target_path)

        return {
            'status': 'success',
            'message': f'螺栓 {bolt_id} 模型训练完成',
            'metrics': metrics,
            'model_version': registry_record,
        }

    def _train_all_bolts(self, force_retrain: bool) -> Dict[str, Any]:
        """
        训练所有螺栓的模型
        """
        # 获取所有螺栓ID
        bolt_ids = self._get_all_bolt_ids()

        results = {
            'total': len(bolt_ids),
            'success': 0,
            'failed': 0,
            'skipped': 0,
            'details': []
        }

        for bolt_id in bolt_ids:
            try:
                result = self._train_single_bolt(bolt_id, force_retrain)
                if result['status'] == 'success':
                    results['success'] += 1
                elif result['status'] == 'skipped':
                    results['skipped'] += 1
                else:
                    results['failed'] += 1
                results['details'].append({
                    'bolt_id': bolt_id,
                    **result
                })
            except Exception as e:
                results['failed'] += 1
                results['details'].append({
                    'bolt_id': bolt_id,
                    'status': 'failed',
                    'message': str(e)
                })

        results['status'] = 'completed'
        results['message'] = f"完成: 成功{results['success']}, 失败{results['failed']}, 跳过{results['skipped']}"

        return results

    def _train_flange_model(
        self,
        flange_id: Optional[str],
        force_retrain: bool
    ) -> Dict[str, Any]:
        """
        训练法兰面模型
        """
        if flange_id:
            return self._train_single_flange(flange_id, force_retrain)
        else:
            return self._train_all_flanges(force_retrain)

    def _train_single_flange(
        self,
        flange_id: str,
        force_retrain: bool
    ) -> Dict[str, Any]:
        """
        训练单个法兰面的模型
        """
        if not force_retrain:
            active = model_registry_service.get_active_version('flange', flange_id)
            if active and active.get('file_path') and os.path.exists(active['file_path']):
                logger.info(f"法兰面模型已有活动版本 {active.get('version')}，跳过: {flange_id}")
                return {'status': 'skipped', 'message': '模型已存在',
                        'model_version': active}

        # 获取训练数据
        data, labels, data_start, data_end = self._load_flange_training_data(flange_id)

        if len(data) < 50:
            logger.warning(f"训练数据不足: {flange_id}")
            return {'status': 'failed', 'message': '训练数据不足'}

        # 预分配版本号并确定独立文件路径
        version = model_registry_service.peek_next_version('flange', flange_id)
        target_path = self._versioned_model_path('flange', flange_id, version)

        # 创建并训练模型
        model = FlangeAttentionModel(flange_id=flange_id)

        # 训练
        history = model.train(
            train_data=data,
            train_labels=labels
        )

        # 保存模型到版本化路径
        model_path = model.save(path=str(target_path))

        # 计算训练数据基线统计
        flat_values = []
        for sample in data:
            for series in sample:
                for v in series:
                    flat_values.append(float(v))
        baseline_stats = self._compute_baseline_stats(np.array(flat_values)) if flat_values else {}

        # 记录训练历史
        self.training_history[f'flange_{flange_id}'] = {
            'trained_at': datetime.now(),
            'samples': len(data),
            'final_val_acc': history['val_acc'][-1] if history['val_acc'] else None
        }

        metrics = {
            'train_acc': history['train_acc'][-1],
            'val_acc': history['val_acc'][-1],
        }

        # 登记到模型注册中心
        registry_record = model_registry_service.register(
            model_type='flange',
            node_id=flange_id,
            file_path=model_path if isinstance(model_path, str) else str(model_path),
            metrics=metrics,
            sample_count=len(data),
            training_params={
                'batch_size': config.get('model.training.batch_size', 32),
                'epochs': config.get('model.training.epochs', 100),
                'learning_rate': config.get('model.training.learning_rate', 0.001),
            },
            data_start=data_start,
            data_end=data_end,
            baseline_stats=baseline_stats,
            trained_by='training_service',
            notes=f'法兰面 {flange_id} 自动训练',
            version=version,
        )

        # 同步到规范路径（向后兼容）
        self._sync_canonical_model('flange', flange_id, target_path)

        return {
            'status': 'success',
            'message': f'法兰面 {flange_id} 模型训练完成',
            'metrics': metrics,
            'model_version': registry_record,
        }

    def _train_all_flanges(self, force_retrain: bool) -> Dict[str, Any]:
        """
        训练所有法兰面的模型
        """
        flange_ids = self._get_all_flange_ids()

        results = {
            'total': len(flange_ids),
            'success': 0,
            'failed': 0,
            'skipped': 0,
            'details': []
        }

        for flange_id in flange_ids:
            try:
                result = self._train_single_flange(flange_id, force_retrain)
                if result['status'] == 'success':
                    results['success'] += 1
                elif result['status'] == 'skipped':
                    results['skipped'] += 1
                else:
                    results['failed'] += 1
                results['details'].append({
                    'flange_id': flange_id,
                    **result
                })
            except Exception as e:
                results['failed'] += 1
                results['details'].append({
                    'flange_id': flange_id,
                    'status': 'failed',
                    'message': str(e)
                })

        results['status'] = 'completed'
        results['message'] = f"完成: 成功{results['success']}, 失败{results['failed']}, 跳过{results['skipped']}"

        return results

    def _load_bolt_training_data(
        self,
        bolt_id: str
    ) -> Tuple[np.ndarray, np.ndarray, Optional[datetime], Optional[datetime]]:
        """
        加载螺栓训练数据

        尝试从数据库加载，如果没有则从CSV加载。
        返回 (values, labels, data_start, data_end)。
        """
        # 尝试从数据库加载
        try:
            with get_db() as db:
                if bolt_id.isdigit():
                    data = db.query(BoltData).filter(
                        BoltData.sensor_id == int(bolt_id)
                    ).order_by(BoltData.create_time.asc()).all()
                else:
                    data = db.query(BoltData).filter(
                        BoltData.position == str(bolt_id)
                    ).order_by(BoltData.create_time.asc()).all()

                if data and len(data) >= 100:
                    # 在session内提取所有值（避免detached instance错误）
                    rows = [(d.ptf, d.create_time) for d in data if d.ptf is not None]
                    values = np.array([r[0] for r in rows], dtype=float)
                    labels = self._generate_labels(values)
                    times = [r[1] for r in rows if r[1] is not None]
                    data_start = min(times) if times else None
                    data_end = max(times) if times else None
                    return values, labels, data_start, data_end
        except Exception as e:
            logger.warning(f"从数据库加载失败: {e}")

        # 从CSV加载
        return self._load_bolt_from_csv(bolt_id)

    def _load_bolt_from_csv(
        self,
        bolt_id: str
    ) -> Tuple[np.ndarray, np.ndarray, Optional[datetime], Optional[datetime]]:
        """
        从CSV文件加载螺栓数据。
        返回 (values, labels, data_start, data_end)。
        """
        csv_path = Path('data/data_bolt.csv')
        if not csv_path.exists():
            logger.warning(f"CSV文件不存在: {csv_path}")
            return np.array([]), np.array([]), None, None

        try:
            df = pd.read_csv(csv_path)

            # 尝试匹配螺栓ID
            if '螺栓id' in df.columns:
                bolt_data = df[df['螺栓id'] == bolt_id]
            elif 'bolt_id' in df.columns:
                bolt_data = df[df['bolt_id'] == bolt_id]
            else:
                bolt_data = df

            if len(bolt_data) == 0:
                return np.array([]), np.array([]), None, None

            # 获取预紧力列
            if '预紧力' in bolt_data.columns:
                values = bolt_data['预紧力'].values
            elif 'ptf' in bolt_data.columns:
                values = bolt_data['ptf'].values
            else:
                return np.array([]), np.array([]), None, None

            labels = self._generate_labels(values)

            # 尝试提取时间范围
            data_start = data_end = None
            for time_col in ['采集时间', 'create_time', 'timestamp', '时间']:
                if time_col in bolt_data.columns:
                    try:
                        ts = pd.to_datetime(bolt_data[time_col])
                        data_start = ts.min().to_pydatetime()
                        data_end = ts.max().to_pydatetime()
                    except Exception:
                        pass
                    break

            return values, labels, data_start, data_end

        except Exception as e:
            logger.error(f"读取CSV失败: {e}")
            return np.array([]), np.array([]), None, None

    def _load_flange_training_data(
        self,
        flange_id: str
    ) -> Tuple[List[List[np.ndarray]], np.ndarray, Optional[datetime], Optional[datetime]]:
        """
        加载法兰面训练数据。
        返回 (samples, labels, data_start, data_end)。
        """
        # 从CSV加载
        csv_path = Path('data/data_flm.csv')
        if not csv_path.exists():
            logger.warning(f"CSV文件不存在: {csv_path}")
            return [], np.array([]), None, None

        try:
            df = pd.read_csv(csv_path)

            # 尝试匹配法兰面ID
            if '法兰面' in df.columns:
                flange_data = df[df['法兰面'] == flange_id]
            else:
                flange_data = df

            if len(flange_data) == 0:
                return [], np.array([]), None, None

            # 提取时间范围
            data_start = data_end = None
            for time_col in ['采集时间', 'create_time', 'timestamp', '时间']:
                if time_col in flange_data.columns:
                    try:
                        ts = pd.to_datetime(flange_data[time_col])
                        data_start = ts.min().to_pydatetime()
                        data_end = ts.max().to_pydatetime()
                    except Exception:
                        pass
                    break

            # 按时间分组，创建样本
            samples = []
            labels = []

            if '螺栓id' in flange_data.columns:
                for time_group in flange_data.groupby('采集时间'):
                    bolt_data = []
                    for bolt_id in time_group[1]['螺栓id'].unique():
                        bolt_df = time_group[1][time_group[1]['螺栓id'] == bolt_id]
                        if '预紧力' in bolt_df.columns:
                            bolt_data.append(bolt_df['预紧力'].values)

                    if bolt_data:
                        samples.append(bolt_data)
                        labels.append(0)

            return samples, np.array(labels), data_start, data_end

        except Exception as e:
            logger.error(f"读取CSV失败: {e}")
            return [], np.array([]), None, None

    def _generate_labels(self, data: np.ndarray) -> np.ndarray:
        """
        根据规则生成训练标签

        基于预紧力值自动生成状态标签。
        """
        thresholds = config.get('risk_assessment.preload_thresholds', {})
        min_normal = thresholds.get('min_normal', 400)
        max_normal = thresholds.get('max_normal', 800)

        labels = np.zeros(len(data), dtype=int)

        for i, val in enumerate(data):
            if val < min_normal * 0.5 or val > max_normal * 1.5:
                labels[i] = 4  # 故障
            elif val < min_normal * 0.7 or val > max_normal * 1.3:
                labels[i] = 3  # 紧急预警
            elif val < min_normal * 0.9 or val > max_normal * 1.1:
                labels[i] = 2  # 检查预警
            elif val < min_normal or val > max_normal:
                labels[i] = 1  # 关注预警
            else:
                labels[i] = 0  # 正常

        return labels

    def _compute_baseline_stats(self, data: np.ndarray,
                                 timestamps: Optional[List[Any]] = None) -> Dict[str, Any]:
        """
        计算训练数据的基线统计特征，供漂移监控对比使用。

        包含：样本量、均值、标准差、分位数、异常比例、波动率、
        趋势斜率、缺失率、采样时间范围、采样间隔。
        """
        if data is None or len(data) == 0:
            return {}
        v = np.asarray(data, dtype=float)
        q25, q50, q75 = [float(x) for x in np.percentile(v, [25, 50, 75])]
        iqr = q75 - q25 if q75 > q25 else (float(np.std(v)) * 2 or 1.0)
        lower = q25 - 1.5 * iqr
        upper = q75 + 1.5 * iqr
        anomaly_ratio = float(np.mean((v < lower) | (v > upper)))
        mean_val = float(np.mean(v))
        std_val = float(np.std(v))
        volatility = float(std_val / abs(mean_val)) if abs(mean_val) > 1e-6 else 0.0

        # 趋势斜率（线性拟合）
        if len(v) >= 2:
            x = np.arange(len(v), dtype=float)
            slope = float(np.polyfit(x, v, 1)[0])
        else:
            slope = 0.0

        # 采样时间范围与间隔
        data_start = data_end = None
        sampling_interval_sec = None
        missing_rate = None
        if timestamps and len(timestamps) == len(v):
            ts_parsed = []
            for t in timestamps:
                if isinstance(t, datetime):
                    ts_parsed.append(t)
                else:
                    try:
                        ts_parsed.append(pd.to_datetime(t).to_pydatetime())
                    except Exception:
                        ts_parsed = None
                        break
            if ts_parsed and len(ts_parsed) >= 2:
                ts_sorted = sorted(ts_parsed)
                data_start = ts_sorted[0]
                data_end = ts_sorted[-1]
                total_span = (data_end - data_start).total_seconds()
                if total_span > 0 and len(ts_sorted) > 1:
                    # 中位数采样间隔
                    deltas = np.diff([t.timestamp() for t in ts_sorted])
                    sampling_interval_sec = float(np.median(deltas))
                    # 缺失率：根据期望采样点数估算
                    expected = int(total_span / sampling_interval_sec) + 1 if sampling_interval_sec > 0 else len(v)
                    if expected > len(v):
                        missing_rate = float(expected - len(v)) / float(expected)
                    else:
                        missing_rate = 0.0

        return {
            'count': int(len(v)),
            'mean': mean_val,
            'std': std_val,
            'min': float(np.min(v)),
            'max': float(np.max(v)),
            'q25': q25, 'q50': q50, 'q75': q75,
            'anomaly_ratio': anomaly_ratio,
            'volatility': volatility,
            'slope': slope,
            'missing_rate': missing_rate,
            'sampling_interval_sec': sampling_interval_sec,
            'data_start': data_start.isoformat() if data_start else None,
            'data_end': data_end.isoformat() if data_end else None,
            'computed_at': datetime.now().isoformat(),
        }

    def _get_all_bolt_ids(self) -> List[str]:
        """获取所有螺栓ID"""
        try:
            with get_db() as db:
                from sqlalchemy import distinct
                result = db.query(distinct(BoltData.sensor_id)).all()
                return [str(r[0]) for r in result]
        except Exception:
            # 从CSV获取
            csv_path = Path('data/data_bolt.csv')
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                if '螺栓id' in df.columns:
                    return df['螺栓id'].unique().tolist()
            return []

    def _get_all_flange_ids(self) -> List[str]:
        """获取所有法兰面ID"""
        try:
            with get_db() as db:
                from sqlalchemy import text
                query = text("""
                    SELECT DISTINCT CONCAT(collector_id, '-', splitter_num, '-', position)
                    FROM sc_bolt_data
                """)
                result = db.execute(query)
                return [r[0] for r in result.fetchall()]
        except Exception:
            # 从CSV获取
            csv_path = Path('data/data_flm.csv')
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                if '法兰面' in df.columns:
                    return df['法兰面'].unique().tolist()
            return []

    def get_model_info(
        self,
        model_type: str,
        node_id: str
    ) -> Dict[str, Any]:
        """
        获取模型信息
        """
        if model_type == 'bolt':
            model_path = self.model_save_path / f"bolt_lstm_{node_id}.pt"
        else:
            model_path = self.model_save_path / f"flange_attention_{node_id}.pt"

        history_key = f"{model_type}_{node_id}"
        history = self.training_history.get(history_key, {})

        return {
            'is_trained': model_path.exists(),
            'last_training_time': history.get('trained_at'),
            'training_samples': history.get('samples'),
            'validation_accuracy': history.get('final_val_acc')
        }

    def train_from_csv(
        self,
        bolt_csv: Optional[str] = None,
        flange_csv: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        从CSV文件训练所有模型

        Args:
            bolt_csv: 螺栓数据CSV路径
            flange_csv: 法兰面数据CSV路径
        """
        results = {
            'bolt_results': None,
            'flange_results': None
        }

        if bolt_csv or Path('data/data_bolt.csv').exists():
            logger.info("开始训练螺栓模型...")
            results['bolt_results'] = self._train_all_bolts(force_retrain=True)

        if flange_csv or Path('data/data_flm.csv').exists():
            logger.info("开始训练法兰面模型...")
            results['flange_results'] = self._train_all_flanges(force_retrain=True)

        return results

    def execute_retrain_task(self, task_id: int) -> Dict[str, Any]:
        """
        执行一条重训任务，更新任务状态并关联产出的模型版本。

        Args:
            task_id: RetrainTask 主键ID

        Returns:
            Dict: 执行结果
        """
        from app.utils.database import RetrainTask, get_db as _get_db

        task_info: Dict[str, Any] = {'task_id': task_id}
        try:
            with _get_db() as db:
                if db is None:
                    return {'status': 'failed', 'message': '数据库不可用'}
                task = db.query(RetrainTask).filter(RetrainTask.id == task_id).first()
                if task is None:
                    return {'status': 'failed', 'message': f'任务不存在: {task_id}'}
                if task.status in ('done', 'cancelled'):
                    return {'status': 'skipped', 'message': f'任务状态为 {task.status}'}
                task.status = 'processing'
                task.updated_at = datetime.now()
                model_type = task.model_type
                node_id = task.node_id
                db.flush()
            # 在事务外执行训练（训练耗时较长）
            result = self.train_model(model_type, node_id=node_id, force_retrain=True)
            model_version_id = None
            if isinstance(result, dict):
                mv = result.get('model_version')
                if mv and isinstance(mv, dict):
                    model_version_id = mv.get('id')

            with _get_db() as db:
                if db is not None:
                    task = db.query(RetrainTask).filter(RetrainTask.id == task_id).first()
                    if task is not None:
                        if result.get('status') == 'success':
                            task.status = 'done'
                            task.result_message = result.get('message', '训练成功')
                        else:
                            task.status = 'failed'
                            task.result_message = result.get('message', '训练失败')
                        task.result_model_version_id = model_version_id
                        task.completed_at = datetime.now()
                        task.updated_at = datetime.now()
            task_info['status'] = result.get('status', 'failed')
            task_info['model_version_id'] = model_version_id
            task_info['result'] = result
            logger.info(f"重训任务 {task_id} 完成: {task_info['status']}")
            return task_info
        except Exception as e:
            logger.error(f"执行重训任务失败: {e}")
            try:
                with _get_db() as db:
                    if db is not None:
                        task = db.query(RetrainTask).filter(RetrainTask.id == task_id).first()
                        if task is not None:
                            task.status = 'failed'
                            task.result_message = str(e)
                            task.completed_at = datetime.now()
                            task.updated_at = datetime.now()
            except Exception:
                pass
            return {'status': 'failed', 'message': str(e)}
