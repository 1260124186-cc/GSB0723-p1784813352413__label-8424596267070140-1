"""
数据漂移监控服务模块

定期对螺栓/法兰面数据进行统计特征分析，与训练基线对比，
识别数据分布漂移和预测输出漂移，并在漂移明显时自动产生重训任务。

漂移分级:
    none    - 无明显变化
    slight  - 轻微变化
    obvious - 明显变化（触发重训）
    severe  - 严重变化（触发重训）

使用示例:
    from app.services.drift_service import DriftMonitorService

    svc = DriftMonitorService()
    result = svc.analyze_node('bolt', 'B001', window_days=7)
    svc.run_all_nodes()  # 调度器调用
"""

import math
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from sqlalchemy import and_, or_, text

from app.utils.config import config
from app.utils.database import (
    get_db, db_manager, BoltData, AbnormalPrediction,
    DriftAnalysis, RetrainTask, ModelRegistry
)
from app.services.model_registry_service import model_registry_service


class DriftMonitorService:
    """
    数据漂移监控服务

    输入漂移: 对比近期原始预紧力数据统计特征 vs 训练基线
    输出漂移: 对比近期预测结果分布 vs 历史预测分布
    """

    LEVELS = ['none', 'slight', 'obvious', 'severe']

    def __init__(self):
        self.cfg = config.get('drift_monitoring', {})
        self.enabled = self.cfg.get('enabled', True)
        self.windows = self.cfg.get('windows', [1, 7, 30])
        self.thresholds = self.cfg.get('thresholds', {
            'none': 0.1, 'slight': 0.25, 'obvious': 0.5
        })
        self.retrain_level = self.cfg.get('retrain_trigger_level', 'obvious')
        self.output_cfg = self.cfg.get('output_drift', {})
        self.min_samples = self.cfg.get('min_samples', 30)

    # ==================== 统计特征计算 ====================

    @staticmethod
    def compute_stats(values: np.ndarray, expected_count: Optional[int] = None,
                       timestamps: Optional[List[Any]] = None) -> Dict[str, Any]:
        """
        计算一组数据的统计特征，包括均值、标准差、分位数、异常点比例、波动率、
        缺失率（基于时间戳推算）、趋势斜率等。
        """
        if values is None or len(values) == 0:
            return {
                'count': 0, 'mean': None, 'std': None, 'min': None, 'max': None,
                'q25': None, 'q50': None, 'q75': None,
                'anomaly_ratio': None, 'volatility': None, 'missing_rate': None,
                'slope': None, 'sampling_interval_sec': None,
            }
        v = np.asarray(values, dtype=float)
        mean = float(np.mean(v))
        std = float(np.std(v))
        q25, q50, q75 = [float(x) for x in np.percentile(v, [25, 50, 75])]
        iqr = q75 - q25 if q75 > q25 else (std * 2 if std > 0 else 1.0)
        lower = q25 - 1.5 * iqr
        upper = q75 + 1.5 * iqr
        anomaly_ratio = float(np.mean((v < lower) | (v > upper)))
        volatility = float(std / abs(mean)) if abs(mean) > 1e-6 else 0.0
        if len(v) >= 2:
            x = np.arange(len(v), dtype=float)
            slope = float(np.polyfit(x, v, 1)[0])
        else:
            slope = 0.0

        # 缺失率：优先基于时间戳计算，其次用 expected_count
        missing_rate = None
        sampling_interval_sec = None
        if timestamps and len(timestamps) == len(v):
            try:
                ts = []
                for t in timestamps:
                    if isinstance(t, datetime):
                        ts.append(t)
                    else:
                        ts.append(pd.to_datetime(t).to_pydatetime())
                if len(ts) >= 2:
                    ts_sorted = sorted(ts)
                    total_span = (ts_sorted[-1] - ts_sorted[0]).total_seconds()
                    deltas = np.diff([t.timestamp() for t in ts_sorted])
                    sampling_interval_sec = float(np.median(deltas)) if len(deltas) > 0 else None
                    if sampling_interval_sec and sampling_interval_sec > 0 and total_span > 0:
                        expected = int(total_span / sampling_interval_sec) + 1
                        if expected > len(v):
                            missing_rate = float(expected - len(v)) / float(expected)
                        else:
                            missing_rate = 0.0
            except Exception:
                pass
        if missing_rate is None and expected_count and expected_count > len(v):
            missing_rate = float(expected_count - len(v)) / float(expected_count)
        if missing_rate is None:
            missing_rate = 0.0

        return {
            'count': int(len(v)),
            'mean': mean,
            'std': std,
            'min': float(np.min(v)),
            'max': float(np.max(v)),
            'q25': q25, 'q50': q50, 'q75': q75,
            'anomaly_ratio': anomaly_ratio,
            'volatility': volatility,
            'missing_rate': missing_rate,
            'slope': slope,
            'sampling_interval_sec': sampling_interval_sec,
        }

    # ==================== 漂移分数计算 ====================

    @staticmethod
    def _safe_ratio(cur: Optional[float], base: Optional[float]) -> float:
        if cur is None or base is None:
            return 0.0
        if abs(base) < 1e-6:
            return 0.0 if abs(cur) < 1e-6 else 1.0
        return abs(cur - base) / abs(base)

    def _psi(self, cur_count: int, base_count: int,
             cur_total: int, base_total: int) -> float:
        """
        简化 PSI（Population Stability Index）计算，用于分箱占比比较。
        """
        cur_pct = (cur_count / cur_total) if cur_total > 0 else 0.0
        base_pct = (base_count / base_total) if base_total > 0 else 0.0
        eps = 1e-6
        cur_pct = max(cur_pct, eps)
        base_pct = max(base_pct, eps)
        return (cur_pct - base_pct) * math.log(cur_pct / base_pct)

    def compute_input_drift(
        self, current_stats: Dict[str, Any], baseline_stats: Dict[str, Any]
    ) -> Tuple[float, Dict[str, Any]]:
        """
        对比当前统计与基线统计，计算输入漂移分数 0-1，并返回各维度详情。

        对均值/标准差/分位数/波动率使用相对偏差；
        对异常比例/缺失率使用绝对差；
        对趋势斜率做量纲归一化比较。
        """
        if not baseline_stats or baseline_stats.get('count', 0) == 0:
            return 0.0, {'reason': 'no_baseline'}
        if not current_stats or current_stats.get('count', 0) < self.min_samples:
            return 0.0, {'reason': 'insufficient_current_data'}

        detail = {}

        def _rel_score(cur, base):
            """相对偏差映射到0-1：100%相对偏差即满分，50%偏差得0.5分"""
            ratio = self._safe_ratio(cur, base)
            return min(ratio, 1.0), ratio

        # 相对偏差指标
        rel_metrics = ['mean', 'std', 'q25', 'q50', 'q75', 'volatility']
        weights = {
            'mean': 0.25, 'std': 0.15, 'q25': 0.05, 'q50': 0.05, 'q75': 0.05,
            'anomaly_ratio': 0.15, 'volatility': 0.10,
            'slope': 0.10, 'missing_rate': 0.10,
        }

        for m in rel_metrics:
            score, ratio = _rel_score(current_stats.get(m), baseline_stats.get(m))
            detail[f'{m}_rel_diff'] = ratio
            detail[f'{m}_score'] = score

        # 异常比例：绝对差（0~1），直接作为分数
        ar_cur = current_stats.get('anomaly_ratio') or 0.0
        ar_base = baseline_stats.get('anomaly_ratio') or 0.0
        ar_diff = abs(float(ar_cur) - float(ar_base))
        detail['anomaly_ratio_abs_diff'] = ar_diff
        detail['anomaly_ratio_score'] = min(ar_diff * 2.0, 1.0)  # 50%差异即满分

        # 缺失率：绝对差
        mr_cur = current_stats.get('missing_rate') or 0.0
        mr_base = baseline_stats.get('missing_rate') or 0.0
        mr_diff = abs(float(mr_cur) - float(mr_base))
        detail['missing_rate_abs_diff'] = mr_diff
        detail['missing_rate_score'] = min(mr_diff * 2.0, 1.0)

        # 趋势斜率：用均值归一化
        slope_cur = current_stats.get('slope')
        slope_base = baseline_stats.get('slope')
        mean_cur = current_stats.get('mean') or 1.0
        mean_base = baseline_stats.get('mean') or 1.0
        if slope_cur is not None and slope_base is not None:
            # 归一化斜率（每步变化率）
            norm_cur = abs(slope_cur) / max(abs(mean_cur), 1e-6)
            norm_base = abs(slope_base) / max(abs(mean_base), 1e-6)
            # 方向变化也是漂移
            sign_changed = (slope_cur * slope_base < 0) and (abs(slope_cur) + abs(slope_base) > 1e-6)
            slope_diff = abs(norm_cur - norm_base)
            if sign_changed:
                slope_diff = max(slope_diff, norm_cur + norm_base)
            detail['slope_norm_cur'] = norm_cur
            detail['slope_norm_base'] = norm_base
            detail['slope_sign_changed'] = sign_changed
            detail['slope_score'] = min(slope_diff * 50.0, 1.0)  # 2%归一化斜率差即满分
        else:
            detail['slope_score'] = 0.0

        total = 0.0
        for m, w in weights.items():
            total += detail[f'{m}_score'] * w
        total = float(max(0.0, min(1.0, total)))
        detail['input_drift_score'] = total
        return total, detail

    def compute_output_drift(
        self,
        node_type: str,
        node_id: str,
        window_days: int,
    ) -> Tuple[float, Dict[str, Any]]:
        """
        基于预测结果表统计：最近窗口 vs 上一个等长窗口的状态分布、高等级占比、平均置信度。
        """
        detail: Dict[str, Any] = {}
        if not db_manager.is_connected():
            return 0.0, {'reason': 'db_unavailable'}

        ratio_threshold = self.output_cfg.get('ratio_change_threshold', 0.15)
        surge_threshold = self.output_cfg.get('high_level_surge_ratio', 0.2)
        conf_drop_threshold = self.output_cfg.get('avg_confidence_drop', 0.1)

        try:
            with get_db() as db:
                if db is None:
                    return 0.0, {'reason': 'db_unavailable'}
                now = datetime.now()
                cur_start = now - timedelta(days=window_days)
                prev_start = now - timedelta(days=window_days * 2)

                base_query = db.query(AbnormalPrediction).filter(
                    AbnormalPrediction.node_type == ('螺栓' if node_type == 'bolt' else '法兰面')
                )
                if node_type == 'bolt':
                    if str(node_id).isdigit():
                        base_query = base_query.filter(or_(
                            AbnormalPrediction.node_id_str == str(node_id),
                            and_(AbnormalPrediction.node_id_str.is_(None),
                                 AbnormalPrediction.bolt_id == int(node_id))
                        ))
                    else:
                        base_query = base_query.filter(
                            AbnormalPrediction.node_id_str == str(node_id))
                else:
                    base_query = base_query.filter(or_(
                        AbnormalPrediction.flm_id == str(node_id),
                        AbnormalPrediction.node_id_str == str(node_id)
                    ))

                cur_records = base_query.filter(
                    AbnormalPrediction.create_time >= cur_start
                ).all()
                prev_records = base_query.filter(
                    and_(AbnormalPrediction.create_time >= prev_start,
                         AbnormalPrediction.create_time < cur_start)
                ).all()
        except Exception as e:
            logger.warning(f"输出漂移查询失败: {e}")
            return 0.0, {'reason': f'query_error: {e}'}

        def _dist(records):
            dist = {i: 0 for i in range(5)}
            confs = []
            for r in records:
                code = self._pw_type_to_code(r.pw_type)
                if code is not None:
                    dist[code] += 1
                if r.confidence is not None:
                    confs.append(float(r.confidence))
            return dist, confs

        cur_dist, cur_conf = _dist(cur_records)
        prev_dist, prev_conf = _dist(prev_records)
        cur_total = sum(cur_dist.values())
        prev_total = sum(prev_dist.values())

        detail['current_total'] = cur_total
        detail['previous_total'] = prev_total
        detail['current_distribution'] = cur_dist
        detail['previous_distribution'] = prev_dist

        if cur_total < self.min_samples or prev_total < self.min_samples:
            return 0.0, {**detail, 'reason': 'insufficient_output_samples'}

        # 分布 PSI 累加
        psi_total = 0.0
        for code in range(5):
            psi_total += self._psi(cur_dist[code], prev_dist[code], cur_total, prev_total)
        # PSI > 0.25 视为明显漂移，映射到 0~1
        dist_score = min(psi_total / 0.5, 1.0)

        # 高等级（>=2 检查级）占比变化
        cur_high = sum(cur_dist[c] for c in range(2, 5)) / cur_total
        prev_high = sum(prev_dist[c] for c in range(2, 5)) / prev_total
        high_surge = max(0.0, cur_high - prev_high)
        high_score = min(high_surge / max(surge_threshold, 0.01), 1.0)

        # 平均置信度变化
        cur_avg_conf = float(np.mean(cur_conf)) if cur_conf else 1.0
        prev_avg_conf = float(np.mean(prev_conf)) if prev_conf else 1.0
        conf_drop = max(0.0, prev_avg_conf - cur_avg_conf)
        conf_score = min(conf_drop / max(conf_drop_threshold, 0.01), 1.0)

        total = 0.5 * dist_score + 0.3 * high_score + 0.2 * conf_score
        detail.update({
            'psi': psi_total,
            'dist_score': dist_score,
            'current_high_ratio': cur_high,
            'previous_high_ratio': prev_high,
            'high_surge': high_surge,
            'high_score': high_score,
            'current_avg_confidence': cur_avg_conf,
            'previous_avg_confidence': prev_avg_conf,
            'confidence_drop': conf_drop,
            'conf_score': conf_score,
            'output_drift_score': total,
        })
        return float(total), detail

    @staticmethod
    def _pw_type_to_code(pw_type: Optional[str]) -> Optional[int]:
        if not pw_type:
            return None
        mapping = {'正常': 0, '关注级预警': 1, '检查级预警': 2, '紧急级预警': 3, '故障': 4}
        return mapping.get(pw_type)

    # ==================== 分级 ====================

    def _classify_level(self, score: float) -> str:
        if score < self.thresholds.get('none', 0.1):
            return 'none'
        if score < self.thresholds.get('slight', 0.25):
            return 'slight'
        if score < self.thresholds.get('obvious', 0.5):
            return 'obvious'
        return 'severe'

    def _level_meets_trigger(self, level: str) -> bool:
        order = {'none': 0, 'slight': 1, 'obvious': 2, 'severe': 3}
        return order.get(level, 0) >= order.get(self.retrain_level, 2)

    # ==================== 数据获取 ====================

    def _fetch_recent_values(
        self, node_type: str, node_id: str, days: int
    ) -> Tuple[np.ndarray, Optional[Dict[str, Any]], List[Any]]:
        """
        获取节点最近 days 天的预紧力数据。
        返回 (values, baseline_stats, timestamps)
        """
        if not db_manager.is_connected():
            return np.array([]), model_registry_service.get_baseline(node_type, node_id), []
        try:
            with get_db() as db:
                if db is None:
                    return np.array([]), model_registry_service.get_baseline(node_type, node_id), []
                since = datetime.now() - timedelta(days=days)
                if node_type == 'bolt':
                    q = db.query(BoltData.ptf, BoltData.create_time).filter(
                        BoltData.create_time >= since
                    )
                    if str(node_id).isdigit():
                        q = q.filter(BoltData.sensor_id == int(node_id))
                    else:
                        q = q.filter(BoltData.position == str(node_id))
                    rows = q.order_by(BoltData.create_time.asc()).all()
                else:
                    parts = str(node_id).split('-')
                    if len(parts) >= 3:
                        collector_id = int(parts[0])
                        splitter_num = int(parts[1])
                        position = '-'.join(parts[2:])
                        rows = db.query(BoltData.ptf, BoltData.create_time).filter(
                            and_(BoltData.collector_id == collector_id,
                                 BoltData.splitter_num == splitter_num,
                                 BoltData.position == position,
                                 BoltData.create_time >= since)
                        ).order_by(BoltData.create_time.asc()).all()
                    else:
                        rows = []
                values = np.array([r.ptf for r in rows if r.ptf is not None], dtype=float)
                timestamps = [r.create_time for r in rows if r.ptf is not None]
                return values, model_registry_service.get_baseline(node_type, node_id), timestamps
        except Exception as e:
            logger.warning(f"获取漂移数据失败 {node_type}/{node_id}: {e}")
            return np.array([]), model_registry_service.get_baseline(node_type, node_id), []

    # ==================== 核心分析 ====================

    def analyze_node(
        self,
        node_type: str,
        node_id: str,
        window_days: int = 7,
        persist: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """
        对单个节点执行漂移分析，可选持久化到 sci_drift_analysis。
        """
        if not self.enabled:
            return None

        values, baseline, timestamps = self._fetch_recent_values(node_type, node_id, window_days)
        current_stats = self.compute_stats(values, timestamps=timestamps)
        input_score, input_detail = self.compute_input_drift(current_stats, baseline or {})
        output_score, output_detail = self.compute_output_drift(node_type, node_id, window_days)

        # 综合分：输入 0.6 输出 0.4
        combined = 0.6 * input_score + 0.4 * output_score
        level = self._classify_level(combined)

        # 获取当前模型版本
        active = model_registry_service.get_active_version(node_type, node_id)
        model_version_id = active['id'] if active else None

        summary = self._build_summary(node_type, node_id, window_days, level,
                                      current_stats, baseline or {},
                                      input_score, output_score,
                                      input_detail, output_detail)

        record_dict: Dict[str, Any] = {
            'node_type': node_type,
            'node_id': str(node_id),
            'window': f'{window_days}d',
            'analyzed_at': datetime.now(),
            'model_version_id': model_version_id,
            'current_stats': current_stats,
            'baseline_stats': baseline or {},
            'input_drift_score': round(input_score, 4),
            'output_drift_score': round(output_score, 4),
            'drift_level': level,
            'input_detail': input_detail,
            'output_detail': output_detail,
            'triggered_retrain': False,
            'summary': summary,
        }

        retrain_task_id = None
        if persist and self._level_meets_trigger(level) and db_manager.is_connected():
            retrain_task_id = self._create_retrain_task(
                node_type, node_id, level, summary, window_days
            )
            record_dict['triggered_retrain'] = retrain_task_id is not None
            record_dict['retrain_task_id'] = retrain_task_id

        if persist and db_manager.is_connected():
            try:
                with get_db() as db:
                    if db is not None:
                        rec = DriftAnalysis(**record_dict)
                        db.add(rec)
                        db.flush()
                        record_dict['id'] = rec.id
            except Exception as e:
                logger.error(f"保存漂移分析失败: {e}")

        return record_dict

    def _create_retrain_task(
        self,
        node_type: str,
        node_id: str,
        level: str,
        reason: str,
        window_days: int,
    ) -> Optional[int]:
        """根据漂移等级自动创建重训任务，避免重复创建"""
        try:
            with get_db() as db:
                if db is None:
                    return None
                # 同一节点 1 天内只创建一个 pending 任务
                since = datetime.now() - timedelta(days=1)
                existing = db.query(RetrainTask).filter(and_(
                    RetrainTask.model_type == node_type,
                    RetrainTask.node_id == str(node_id),
                    RetrainTask.status.in_(['pending', 'processing']),
                    RetrainTask.created_at >= since,
                )).first()
                if existing:
                    return existing.id
                priority = {'obvious': 6, 'severe': 9}.get(level, 5)
                task = RetrainTask(
                    model_type=node_type,
                    node_type=node_type,
                    node_id=str(node_id),
                    trigger_source='drift',
                    reason=reason,
                    status='pending',
                    priority=priority,
                    params={'window_days': window_days, 'drift_level': level},
                    created_at=datetime.now(),
                    updated_at=datetime.now(),
                )
                db.add(task)
                db.flush()
                logger.info(f"已创建重训任务: {node_type}/{node_id} level={level} id={task.id}")
                return task.id
        except Exception as e:
            logger.error(f"创建重训任务失败: {e}")
            return None

    # ==================== 批量调度 ====================

    def run_all_nodes(self) -> Dict[str, Any]:
        """
        扫描所有节点，按配置的多个窗口执行漂移分析。调度器每天调用一次。
        """
        results = {'bolt': [], 'flange': []}
        if not self.enabled:
            return results

        bolt_ids = self._list_all_bolt_ids()
        flange_ids = self._list_all_flange_ids()

        for bid in bolt_ids:
            for w in self.windows:
                try:
                    r = self.analyze_node('bolt', bid, window_days=w, persist=True)
                    if r:
                        results['bolt'].append({
                            'node_id': bid, 'window': f'{w}d',
                            'level': r['drift_level'],
                            'score': round(0.6 * r['input_drift_score'] + 0.4 * r['output_drift_score'], 4),
                        })
                except Exception as e:
                    logger.error(f"漂移分析失败 bolt/{bid}: {e}")

        for fid in flange_ids:
            for w in self.windows:
                try:
                    r = self.analyze_node('flange', fid, window_days=w, persist=True)
                    if r:
                        results['flange'].append({
                            'node_id': fid, 'window': f'{w}d',
                            'level': r['drift_level'],
                            'score': round(0.6 * r['input_drift_score'] + 0.4 * r['output_drift_score'], 4),
                        })
                except Exception as e:
                    logger.error(f"漂移分析失败 flange/{fid}: {e}")

        logger.info(f"漂移监控完成: bolt={len(results['bolt'])}, flange={len(results['flange'])}")
        return results

    def _list_all_bolt_ids(self) -> List[str]:
        if not db_manager.is_connected():
            return []
        try:
            with get_db() as db:
                if db is None:
                    return []
                from sqlalchemy import distinct
                rows = db.query(distinct(BoltData.sensor_id)).all()
                return [str(r[0]) for r in rows]
        except Exception:
            return []

    def _list_all_flange_ids(self) -> List[str]:
        if not db_manager.is_connected():
            return []
        try:
            with get_db() as db:
                if db is None:
                    return []
                rows = db.execute(text(
                    "SELECT DISTINCT CONCAT(collector_id, '-', splitter_num, '-', position) "
                    "FROM sc_bolt_data"
                )).fetchall()
                return [r[0] for r in rows]
        except Exception:
            return []

    # ==================== 摘要生成 ====================

    def _build_summary(
        self,
        node_type: str, node_id: str, window_days: int, level: str,
        cur: Dict[str, Any], base: Dict[str, Any],
        input_score: float, output_score: float,
        input_detail: Dict[str, Any], output_detail: Dict[str, Any],
    ) -> str:
        type_cn = '螺栓' if node_type == 'bolt' else '法兰面'
        level_cn = {'none': '无明显变化', 'slight': '轻微变化',
                    'obvious': '明显变化', 'severe': '严重变化'}[level]

        parts = [f"{type_cn} {node_id} 近{window_days}天数据分布{level_cn}（综合漂移分数 "
                 f"{0.6 * input_score + 0.4 * output_score:.2f}）。"]
        if cur.get('mean') is not None and base.get('mean') is not None:
            parts.append(
                f"当前均值 {cur['mean']:.1f}，基线均值 {base['mean']:.1f}，"
                f"相对偏差 {input_detail.get('mean_rel_diff', 0):.1%}；"
                f"当前标准差 {cur['std']:.2f}，基线 {base['std']:.2f}，"
                f"相对偏差 {input_detail.get('std_rel_diff', 0):.1%}。"
            )
        if cur.get('anomaly_ratio') is not None:
            parts.append(f"异常点比例 {cur['anomaly_ratio']:.1%}。")
        if output_detail.get('current_high_ratio') is not None:
            parts.append(
                f"近期高等级预警占比 {output_detail['current_high_ratio']:.1%}"
                f"（上一窗口 {output_detail['previous_high_ratio']:.1%}），"
                f"平均置信度 {output_detail.get('current_avg_confidence', 0):.2f}。"
            )
        if level in ('obvious', 'severe'):
            parts.append("已自动创建重训任务，建议算法组复核并安排重训。")
        return ' '.join(parts)[:900]


drift_monitor_service = DriftMonitorService()
