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
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import time
from loguru import logger

from app.models.bolt_lstm import BoltLSTMModel
from app.models.flange_attention import FlangeAttentionModel
from app.services.preprocessing import DataPreprocessor
from app.services.feature_engineering import FeatureEngineer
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
        # 训练数据时间范围（由_load_xxx_training_data设置）
        self._bolt_train_time_range = (None, None)
        self._flange_train_time_range = (None, None)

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

    def _train_single_bolt(
        self,
        bolt_id: str,
        force_retrain: bool
    ) -> Dict[str, Any]:
        """
        训练单个螺栓的模型
        """
        # 检查是否需要训练（只检查默认路径是否存在）
        default_model_path = self.model_save_path / f"bolt_lstm_{bolt_id}.pt"
        if default_model_path.exists() and not force_retrain:
            logger.info(f"螺栓模型已存在，跳过: {bolt_id}")
            return {'status': 'skipped', 'message': '模型已存在'}

        # 获取训练数据
        data, labels = self._load_bolt_training_data(bolt_id)

        if len(data) < 100:
            logger.warning(f"训练数据不足: {bolt_id}")
            return {'status': 'failed', 'message': '训练数据不足'}

        # 生成版本号和版本化路径
        version = self._pre_generate_version('bolt', bolt_id)
        versioned_path = self.model_save_path / f"bolt_lstm_{bolt_id}_{version}.pt"

        # 创建并训练模型
        model = BoltLSTMModel(bolt_id=bolt_id)

        # 计算类别权重（处理不平衡）
        num_classes = 5
        class_weights = np.ones(num_classes, dtype=np.float32)
        unique, counts = np.unique(labels, return_counts=True)
        for cls, cnt in zip(unique, counts):
            if 0 <= cls < num_classes:
                class_weights[cls] = len(labels) / (len(unique) * cnt)

        # 训练
        history = model.train(
            train_data=data,
            train_labels=labels,
            class_weights=class_weights
        )

        # 保存模型到版本化路径
        model.save(str(versioned_path))

        # 同时更新默认路径（作为当前版本的快捷方式）
        try:
            import shutil
            shutil.copy2(str(versioned_path), str(default_model_path))
        except Exception as e:
            logger.warning(f"更新默认模型路径失败（非关键）: {e}")

        metrics = {
            'train_acc': float(history['train_acc'][-1]),
            'val_acc': float(history['val_acc'][-1]),
            'train_loss': float(history['train_loss'][-1]),
            'val_loss': float(history['val_loss'][-1])
        }

        baseline_stats = self._compute_baseline_stats(data)

        registry_result = self._register_trained_model(
            model_type='bolt',
            node_id=bolt_id,
            version=version,
            file_path=str(versioned_path),
            metrics=metrics,
            training_params={
                'sequence_length': 100,
                'lstm_units_1': 128,
                'lstm_units_2': 64,
                'dropout_rate': 0.2,
                'batch_size': config.get('model.training.batch_size', 32),
                'epochs': len(history['train_acc'])
            },
            sample_count=len(data),
            baseline_stats=baseline_stats,
            train_start_time=self._bolt_train_time_range[0],
            train_end_time=self._bolt_train_time_range[1],
            trained_by='manual'
        )

        self.training_history[f'bolt_{bolt_id}'] = {
            'trained_at': datetime.now(),
            'samples': len(data),
            'final_val_acc': history['val_acc'][-1] if history['val_acc'] else None,
            'model_version': version
        }

        return {
            'status': 'success',
            'message': f'螺栓 {bolt_id} 模型训练完成',
            'metrics': metrics,
            'model_version': version,
            'model_path': str(versioned_path),
            'registry_status': registry_result.get('status')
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
        default_model_path = self.model_save_path / f"flange_attention_{flange_id}.pt"
        if default_model_path.exists() and not force_retrain:
            logger.info(f"法兰面模型已存在，跳过: {flange_id}")
            return {'status': 'skipped', 'message': '模型已存在'}

        # 获取训练数据
        data, labels = self._load_flange_training_data(flange_id)

        if len(data) < 5:
            logger.warning(f"训练数据不足: {flange_id}, got {len(data)} samples")
            return {'status': 'failed', 'message': '训练数据不足'}

        # 生成版本号和版本化路径
        version = self._pre_generate_version('flange', flange_id)
        versioned_path = self.model_save_path / f"flange_attention_{flange_id}_{version}.pt"

        # 创建并训练模型
        model = FlangeAttentionModel(flange_id=flange_id)

        # 训练
        history = model.train(
            train_data=data,
            train_labels=labels
        )

        # 保存模型到版本化路径
        model.save(str(versioned_path))

        # 更新默认路径
        try:
            import shutil
            shutil.copy2(str(versioned_path), str(default_model_path))
        except Exception as e:
            logger.warning(f"更新默认法兰面模型路径失败: {e}")

        metrics = {
            'train_acc': float(history['train_acc'][-1]),
            'val_acc': float(history['val_acc'][-1])
        }

        all_flange_values = []
        for sample in data:
            if isinstance(sample, list):
                for bolt_arr in sample:
                    if isinstance(bolt_arr, np.ndarray):
                        all_flange_values.extend(bolt_arr.tolist())
                    elif isinstance(bolt_arr, (list, tuple)):
                        for v in bolt_arr:
                            if isinstance(v, (int, float)):
                                all_flange_values.append(float(v))
                    elif isinstance(bolt_arr, (int, float)):
                        all_flange_values.append(float(bolt_arr))
            elif isinstance(sample, np.ndarray):
                all_flange_values.extend(sample.tolist())

        baseline_stats = self._compute_baseline_stats(np.array(all_flange_values)) if all_flange_values else None

        t_start, t_end = self._flange_train_time_range

        registry_result = self._register_trained_model(
            model_type='flange',
            node_id=flange_id,
            version=version,
            file_path=str(versioned_path),
            metrics=metrics,
            training_params={
                'max_bolts': 20,
                'attention_heads': 8,
                'lstm_units': 64,
                'batch_size': config.get('model.training.batch_size', 32)
            },
            sample_count=len(data),
            baseline_stats=baseline_stats,
            train_start_time=t_start,
            train_end_time=t_end,
            trained_by='manual'
        )

        self.training_history[f'flange_{flange_id}'] = {
            'trained_at': datetime.now(),
            'samples': len(data),
            'final_val_acc': history['val_acc'][-1] if history['val_acc'] else None,
            'model_version': version
        }

        return {
            'status': 'success',
            'message': f'法兰面 {flange_id} 模型训练完成',
            'metrics': metrics,
            'model_version': version,
            'model_path': str(versioned_path),
            'registry_status': registry_result.get('status')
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
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        加载螺栓训练数据

        尝试从数据库加载，如果没有则从CSV加载
        """
        try:
            with get_db() as db:
                if bolt_id.isdigit():
                    sensor_filter = BoltData.sensor_id == int(bolt_id)
                else:
                    sensor_filter = BoltData.sensor_id == bolt_id

                rows = db.query(BoltData.ptf, BoltData.create_time).filter(
                    sensor_filter
                ).order_by(BoltData.create_time.asc()).all()

                if rows and len(rows) >= 100:
                    values = np.array([r.ptf for r in rows if r.ptf is not None])
                    times = [r.create_time for r in rows if r.ptf is not None]
                    labels = self._generate_labels(values)
                    if times:
                        self._bolt_train_time_range = (times[0], times[-1])
                    return values, labels
        except Exception as e:
            logger.warning(f"从数据库加载失败: {e}")

        return self._load_bolt_from_csv(bolt_id)

    def _load_bolt_from_csv(
        self,
        bolt_id: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        从CSV文件加载螺栓数据
        """
        csv_path = Path('data/data_bolt.csv')
        if not csv_path.exists():
            logger.warning(f"CSV文件不存在: {csv_path}")
            return np.array([]), np.array([])

        try:
            df = pd.read_csv(csv_path)

            # 尝试匹配螺栓ID
            if '螺栓id' in df.columns:
                bolt_data = df[df['螺栓id'] == bolt_id]
            elif 'bolt_id' in df.columns:
                bolt_data = df[df['bolt_id'] == bolt_id]
            else:
                # 使用所有数据
                bolt_data = df

            if len(bolt_data) == 0:
                return np.array([]), np.array([])

            # 获取预紧力列
            if '预紧力' in bolt_data.columns:
                values = bolt_data['预紧力'].values
            elif 'ptf' in bolt_data.columns:
                values = bolt_data['ptf'].values
            else:
                return np.array([]), np.array([])

            labels = self._generate_labels(values)

            return values, labels

        except Exception as e:
            logger.error(f"读取CSV失败: {e}")
            return np.array([]), np.array([])

    def _load_flange_training_data(
        self,
        flange_id: str
    ) -> Tuple[List[List[np.ndarray]], np.ndarray]:
        """
        加载法兰面训练数据

        优先从数据库加载，其次从CSV加载。
        返回: (multi_bolt_samples, labels)
        - multi_bolt_samples: List of samples, each sample is list of bolt time series (np.ndarray)
        - labels: np.ndarray of labels
        """
        # 先尝试从数据库加载
        try:
            samples, labels = self._load_flange_training_data_from_db(flange_id)
            if samples and len(samples) >= 5:
                return samples, labels
        except Exception as e:
            logger.debug(f"从数据库加载法兰面训练数据失败: {e}")

        # 从CSV加载
        return self._load_flange_training_data_from_csv(flange_id)

    def _load_flange_training_data_from_db(
        self, flange_id: str
    ) -> Tuple[List[List[np.ndarray]], np.ndarray]:
        """从数据库加载法兰面训练数据"""
        parts = flange_id.split('-')
        if len(parts) < 3:
            return [], np.array([])

        collector_id = int(parts[0])
        splitter_num = int(parts[1])
        position = '-'.join(parts[2:])

        with get_db() as db:
            if db is None:
                return [], np.array([])

            from sqlalchemy import distinct
            bolt_ids_row = db.query(distinct(BoltData.sensor_id)).filter(
                BoltData.collector_id == collector_id,
                BoltData.splitter_num == splitter_num,
                BoltData.position == position
            ).all()
            bolt_ids = [r[0] for r in bolt_ids_row]

            if not bolt_ids:
                return [], np.array([])

            bolt_data_map = {}
            min_time = None
            max_time = None

            for bid in bolt_ids:
                rows = db.query(BoltData.ptf, BoltData.create_time).filter(
                    BoltData.sensor_id == bid,
                    BoltData.collector_id == collector_id,
                    BoltData.splitter_num == splitter_num,
                    BoltData.position == position
                ).order_by(BoltData.create_time.asc()).all()

                values = np.array([r.ptf for r in rows if r.ptf is not None])
                times = [r.create_time for r in rows if r.ptf is not None]
                if len(values) > 0:
                    bolt_data_map[bid] = values
                    if times:
                        if min_time is None or times[0] < min_time:
                            min_time = times[0]
                        if max_time is None or times[-1] > max_time:
                            max_time = times[-1]

            if not bolt_data_map:
                return [], np.array([])

            min_len = min(len(v) for v in bolt_data_map.values())
            if min_len < 50:
                return [], np.array([])

            window_size = min(50, min_len)
            step = max(10, window_size // 2)
            samples = []
            labels = []

            all_arrays = [v[:min_len] for v in bolt_data_map.values()]

            for start in range(0, min_len - window_size + 1, step):
                window_bolts = []
                for arr in all_arrays:
                    window_bolts.append(arr[start:start + window_size])

                samples.append(window_bolts)

                window_mean = np.mean([np.mean(b) for b in window_bolts])
                thresholds = config.get('risk_assessment.preload_thresholds', {})
                min_n = thresholds.get('min_normal', 400)
                max_n = thresholds.get('max_normal', 800)

                if window_mean < min_n * 0.7 or window_mean > max_n * 1.3:
                    labels.append(3)
                elif window_mean < min_n * 0.9 or window_mean > max_n * 1.1:
                    labels.append(2)
                elif window_mean < min_n or window_mean > max_n:
                    labels.append(1)
                else:
                    labels.append(0)

            if samples:
                self._flange_train_time_range = (min_time, max_time)

            return samples, np.array(labels)

    def _load_flange_training_data_from_csv(
        self, flange_id: str
    ) -> Tuple[List[List[np.ndarray]], np.ndarray]:
        """从CSV加载法兰面训练数据"""
        csv_path = Path('data/data_flm.csv')
        if not csv_path.exists():
            logger.warning(f"CSV文件不存在: {csv_path}")
            return [], np.array([])

        try:
            df = pd.read_csv(csv_path)

            # 尝试匹配法兰面ID
            if '法兰面' in df.columns:
                flange_data = df[df['法兰面'] == flange_id]
            else:
                flange_data = df

            if len(flange_data) == 0:
                return [], np.array([])

            # 按时间分组，创建样本
            samples = []
            labels = []

            # 这里简化处理，实际应该按时间窗口分组
            if '螺栓id' in flange_data.columns:
                for time_group in flange_data.groupby('采集时间'):
                    bolt_data = []
                    for bolt_id in time_group[1]['螺栓id'].unique():
                        bolt_df = time_group[1][time_group[1]['螺栓id'] == bolt_id]
                        if '预紧力' in bolt_df.columns:
                            bolt_data.append(bolt_df['预紧力'].values)

                    if bolt_data:
                        samples.append(bolt_data)
                        # 简单标签生成
                        labels.append(0)

            return samples, np.array(labels)

        except Exception as e:
            logger.error(f"读取CSV失败: {e}")
            return [], np.array([])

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

    def _register_trained_model(
        self,
        model_type: str,
        node_id: str,
        file_path: str,
        metrics: Dict[str, float],
        training_params: Dict[str, Any],
        sample_count: int,
        version: Optional[str] = None,
        baseline_stats: Optional[Dict] = None,
        train_start_time: Optional[datetime] = None,
        train_end_time: Optional[datetime] = None,
        trained_by: str = 'manual'
    ) -> Dict[str, Any]:
        """训练完成后登记模型版本"""
        try:
            from app.services.model_registry_service import ModelRegistryService
            registry = ModelRegistryService()
            return registry.register_model(
                model_type=model_type,
                node_id=node_id,
                file_path=file_path,
                metrics=metrics,
                training_params=training_params,
                sample_count=sample_count,
                version=version,
                train_start_time=train_start_time,
                train_end_time=train_end_time,
                trained_by=trained_by,
                baseline_stats=baseline_stats
            )
        except Exception as e:
            logger.warning(f"模型登记失败（非关键）: {e}")
            return {'status': 'failed', 'error': str(e), 'version': version}

    def _pre_generate_version(self, model_type: str, node_id: str) -> str:
        """训练前预生成版本号，用于构造版本化保存路径"""
        import random
        prefix = 'bolt_v' if model_type == 'bolt' else 'flange_v'
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        rand = random.randint(10, 99)
        return f"{prefix}{timestamp}_{rand}"

    def _compute_baseline_stats(self, data: np.ndarray) -> Dict[str, Any]:
        """计算训练数据的基线统计特征"""
        if len(data) == 0:
            return {}

        sorted_vals = np.sort(data)
        mean_val = float(np.mean(data))
        std_val = float(np.std(data))

        try:
            hist, bin_edges = np.histogram(data, bins=10, density=True)
            histogram = {
                'counts': hist.tolist(),
                'bin_edges': bin_edges.tolist()
            }
        except Exception:
            histogram = {'counts': [], 'bin_edges': []}

        cv = std_val / mean_val if mean_val != 0 else 0

        return {
            'count': len(data),
            'mean': mean_val,
            'std': std_val,
            'min': float(np.min(data)),
            'max': float(np.max(data)),
            'q25': float(np.percentile(sorted_vals, 25)),
            'q50': float(np.percentile(sorted_vals, 50)),
            'q75': float(np.percentile(sorted_vals, 75)),
            'cv': float(cv),
            'anomaly_ratio': 0.0,
            'volatility': float(np.mean(np.abs(np.diff(data))) / (mean_val + 1e-8)) if len(data) > 1 else 0,
            'histogram': histogram
        }
