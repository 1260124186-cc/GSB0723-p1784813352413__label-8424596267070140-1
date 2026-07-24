"""
数据漂移监控服务模块

定期分析数据分布变化，检测模型输入和输出的漂移情况。

主要功能:
1. 按螺栓和法兰面维度统计最近数据特征
2. 与训练基线比较计算PSI等漂移指标
3. 漂移分级（无/轻微/明显/严重）
4. 预测输出漂移检测（预警突增、置信度下降）
5. 自动触发重训任务

使用示例:
    from app.services.drift_monitor_service import DriftMonitorService

    service = DriftMonitorService()
    service.run_drift_check('bolt', '1001')
"""

import json
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from loguru import logger
from sqlalchemy import text

from app.utils.config import config
from app.utils.database import get_db, BoltData, DriftMonitor, RetrainingTask, AbnormalPrediction, PredictionRecord


class DriftMonitorService:
    """
    数据漂移监控服务类

    检测数据分布变化，预警模型性能退化。
    """

    def __init__(self):
        self.config = config.get('drift_monitor', {})
        self.thresholds = self.config.get('thresholds', {
            'none': 0.1,
            'mild': 0.2,
            'moderate': 0.25,
            'severe': 0.25
        })
        self.windows = self.config.get('check_windows', [1, 7, 30])
        self.pred_config = self.config.get('prediction_drift', {})
        logger.info("数据漂移监控服务初始化完成")

    def run_drift_check(
        self,
        node_type: str,
        node_id: str,
        window_days: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        执行漂移检测

        Args:
            node_type: 节点类型
            node_id: 节点ID
            window_days: 指定窗口天数，None则检测所有配置窗口

        Returns:
            Dict: 检测结果
        """
        results = []
        windows = [window_days] if window_days else self.windows

        for days in windows:
            try:
                result = self._check_window(node_type, node_id, days)
                results.append(result)
            except Exception as e:
                logger.error(f"漂移检测失败 {node_type}/{node_id}/{days}d: {e}")
                results.append({
                    'window_days': days,
                    'status': 'error',
                    'error': str(e)
                })

        return {
            'node_type': node_type,
            'node_id': node_id,
            'check_time': datetime.now().isoformat(),
            'results': results
        }

    def run_all_checks(self) -> Dict[str, Any]:
        """
        对所有节点执行漂移检测
        """
        logger.info("开始全量漂移检测")

        bolt_ids = self._get_all_bolt_ids()
        flange_ids = self._get_all_flange_ids()

        results = {
            'bolts_checked': 0,
            'flanges_checked': 0,
            'drift_detected': 0,
            'retrain_triggered': 0,
            'details': []
        }

        for bolt_id in bolt_ids:
            try:
                result = self.run_drift_check('bolt', str(bolt_id))
                results['bolts_checked'] += 1
                for r in result['results']:
                    if r.get('drift_level') in ('moderate', 'severe'):
                        results['drift_detected'] += 1
                    if r.get('triggered_retrain'):
                        results['retrain_triggered'] += 1
                results['details'].append(result)
            except Exception as e:
                logger.error(f"螺栓 {bolt_id} 漂移检测失败: {e}")

        for flange_id in flange_ids:
            try:
                result = self.run_drift_check('flange', flange_id)
                results['flanges_checked'] += 1
                for r in result['results']:
                    if r.get('drift_level') in ('moderate', 'severe'):
                        results['drift_detected'] += 1
                    if r.get('triggered_retrain'):
                        results['retrain_triggered'] += 1
                results['details'].append(result)
            except Exception as e:
                logger.error(f"法兰面 {flange_id} 漂移检测失败: {e}")

        logger.info(f"漂移检测完成: 螺栓{results['bolts_checked']}, 法兰面{results['flanges_checked']}, "
                    f"漂移{results['drift_detected']}, 触发重训{results['retrain_triggered']}")
        return results

    def get_drift_history(
        self,
        node_type: str,
        node_id: str,
        days: int = 30,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        获取漂移历史记录
        """
        try:
            with get_db() as db:
                if db is None:
                    return []

                since = datetime.now() - timedelta(days=days)
                records = db.query(DriftMonitor).filter(
                    DriftMonitor.node_type == node_type,
                    DriftMonitor.node_id == node_id,
                    DriftMonitor.stats_time >= since
                ).order_by(DriftMonitor.stats_time.desc()).limit(limit).all()

                return [self._record_to_dict(r) for r in records]
        except Exception as e:
            logger.error(f"获取漂移历史失败: {e}")
            return []

    def get_drift_summary(self, days: int = 7) -> Dict[str, Any]:
        """
        获取漂移概览
        """
        try:
            with get_db() as db:
                if db is None:
                    return {'total_nodes': 0, 'by_level': {}}

                since = datetime.now() - timedelta(days=days)
                records = db.query(DriftMonitor).filter(
                    DriftMonitor.stats_time >= since
                ).all()

                by_level = {'none': 0, 'mild': 0, 'moderate': 0, 'severe': 0}
                nodes = set()

                for r in records:
                    key = f"{r.node_type}:{r.node_id}"
                    if key not in nodes:
                        nodes.add(key)
                        if r.drift_level:
                            by_level[r.drift_level] = by_level.get(r.drift_level, 0) + 1

                return {
                    'total_nodes': len(nodes),
                    'by_level': by_level,
                    'moderate_severe_count': by_level.get('moderate', 0) + by_level.get('severe', 0)
                }
        except Exception as e:
            logger.error(f"获取漂移概览失败: {e}")
            return {'total_nodes': 0, 'by_level': {}}

    def _check_window(
        self,
        node_type: str,
        node_id: str,
        window_days: int
    ) -> Dict[str, Any]:
        """检测单个时间窗口的漂移"""
        current_stats = self._compute_current_stats(node_type, node_id, window_days)
        if current_stats is None or current_stats.get('sample_count', 0) < 10:
            return {
                'window_days': window_days,
                'status': 'insufficient_data',
                'sample_count': current_stats.get('sample_count', 0) if current_stats else 0
            }

        baseline = self._get_baseline(node_type, node_id)

        drift_score = 0.0
        drift_details = {}

        if baseline and baseline.get('feature_stats'):
            drift_score, drift_details = self._compute_drift_score(
                current_stats.get('feature_stats', {}),
                baseline['feature_stats']
            )

        prediction_drift = self._check_prediction_drift(node_type, node_id, window_days)

        if prediction_drift.get('has_drift'):
            drift_score = max(drift_score, prediction_drift.get('drift_score', 0))
            drift_details['prediction_drift'] = prediction_drift

        drift_level = self._classify_drift(drift_score)

        baseline_version = baseline.get('version') if baseline else None

        triggered_retrain = False
        if self.config.get('auto_retrain', {}).get('enabled', False):
            min_level = self.config.get('auto_retrain', {}).get('min_drift_level', 'moderate')
            if self._level_severity(drift_level) >= self._level_severity(min_level):
                triggered_retrain = self._trigger_retraining(
                    node_type, node_id, drift_level, drift_score, window_days
                )

        record = DriftMonitor(
            node_type=node_type,
            node_id=node_id,
            window_days=window_days,
            stats_time=datetime.now(),
            feature_stats=json.dumps(current_stats.get('feature_stats', {}), ensure_ascii=False),
            prediction_stats=json.dumps(current_stats.get('prediction_stats', {}), ensure_ascii=False),
            drift_score=drift_score,
            drift_level=drift_level,
            drift_details=json.dumps(drift_details, ensure_ascii=False, default=str),
            baseline_version=baseline_version,
            triggered_retrain=triggered_retrain
        )

        self._save_record(record)

        return {
            'window_days': window_days,
            'status': 'success',
            'sample_count': current_stats.get('sample_count', 0),
            'drift_score': drift_score,
            'drift_level': drift_level,
            'baseline_version': baseline_version,
            'triggered_retrain': triggered_retrain,
            'feature_stats': current_stats.get('feature_stats', {}),
            'drift_details': drift_details
        }

    def _compute_current_stats(
        self,
        node_type: str,
        node_id: str,
        window_days: int
    ) -> Optional[Dict[str, Any]]:
        """计算当前窗口的数据统计特征（严格限定到当前节点）"""
        try:
            since = datetime.now() - timedelta(days=window_days)

            with get_db() as db:
                if db is None:
                    return None

                if node_type == 'bolt':
                    if node_id.isdigit():
                        sensor_filter = BoltData.sensor_id == int(node_id)
                    else:
                        sensor_filter = BoltData.sensor_id == node_id

                    data = db.query(BoltData.ptf).filter(
                        sensor_filter,
                        BoltData.create_time >= since
                    ).order_by(BoltData.create_time.asc()).all()
                    values = np.array([d.ptf for d in data if d.ptf is not None])
                else:
                    parts = node_id.split('-')
                    if len(parts) < 3:
                        return None
                    collector_id = int(parts[0])
                    splitter_num = int(parts[1])
                    position = '-'.join(parts[2:])

                    data = db.query(BoltData.ptf).filter(
                        BoltData.collector_id == collector_id,
                        BoltData.splitter_num == splitter_num,
                        BoltData.position == position,
                        BoltData.create_time >= since
                    ).all()
                    values = np.array([d.ptf for d in data if d.ptf is not None])

                if len(values) == 0:
                    return {'sample_count': 0, 'feature_stats': {}}

                feature_stats = self._compute_feature_stats(values)

                prediction_stats = self._compute_prediction_stats(node_type, node_id, since)

                return {
                    'sample_count': len(values),
                    'feature_stats': feature_stats,
                    'prediction_stats': prediction_stats
                }

        except Exception as e:
            logger.error(f"计算统计特征失败: {e}")
            return None

    def _compute_feature_stats(self, values: np.ndarray) -> Dict[str, Any]:
        """计算数据特征统计量"""
        if len(values) == 0:
            return {}

        sorted_vals = np.sort(values)
        q25 = float(np.percentile(sorted_vals, 25))
        q50 = float(np.percentile(sorted_vals, 50))
        q75 = float(np.percentile(sorted_vals, 75))

        mean_val = float(np.mean(values))
        std_val = float(np.std(values))
        cv = std_val / mean_val if mean_val != 0 else 0

        threshold_high = mean_val + 3 * std_val
        threshold_low = mean_val - 3 * std_val
        anomaly_ratio = float(np.sum((values > threshold_high) | (values < threshold_low)) / len(values))

        missing_count = 0
        volatility = float(np.mean(np.abs(np.diff(values))) / (mean_val + 1e-8)) if len(values) > 1 else 0

        hist, bin_edges = np.histogram(values, bins=10, density=True)

        return {
            'count': len(values),
            'mean': mean_val,
            'std': std_val,
            'min': float(np.min(values)),
            'max': float(np.max(values)),
            'q25': q25,
            'q50': q50,
            'q75': q75,
            'cv': float(cv),
            'anomaly_ratio': anomaly_ratio,
            'volatility': volatility,
            'missing_count': missing_count,
            'histogram': {
                'counts': hist.tolist(),
                'bin_edges': bin_edges.tolist()
            }
        }

    def _compute_prediction_stats(
        self,
        node_type: str,
        node_id: str,
        since: datetime
    ) -> Dict[str, Any]:
        """
        计算预测输出统计（严格限定到当前节点）

        从PredictionRecord表读取，包含：
        - 风险评分分布（mean/std/分位数）
        - 状态分布
        - 置信度分布
        - 高等级低置信异常（可能模型不确定）
        - 预警率
        """
        try:
            with get_db() as db:
                if db is None:
                    return {}

                if node_type == 'bolt':
                    if node_id.isdigit():
                        nid_filter = PredictionRecord.node_id == str(int(node_id))
                    else:
                        nid_filter = PredictionRecord.node_id == node_id
                else:
                    nid_filter = PredictionRecord.node_id == node_id

                records = db.query(PredictionRecord).filter(
                    PredictionRecord.node_type == node_type,
                    nid_filter,
                    PredictionRecord.prediction_time >= since
                ).order_by(PredictionRecord.prediction_time.asc()).all()

                if not records:
                    return {'count': 0}

                risk_scores = []
                confidences = []
                status_codes = []
                high_level_low_conf = 0
                status_counts = {}

                for r in records:
                    if r.risk_score is not None:
                        risk_scores.append(float(r.risk_score))
                    if r.confidence is not None:
                        confidences.append(float(r.confidence))
                    if r.status_code is not None:
                        status_codes.append(int(r.status_code))
                        status_label = r.status or f'code_{r.status_code}'
                        status_counts[status_label] = status_counts.get(status_label, 0) + 1

                        # 高等级低置信：预警等级≥2但置信度<0.6
                        if int(r.status_code) >= 2 and r.confidence is not None and float(r.confidence) < 0.6:
                            high_level_low_conf += 1

                total = len(records)
                high_level_count = sum(1 for c in status_codes if c >= 2)

                risk_stats = {}
                if risk_scores:
                    risk_arr = np.array(risk_scores)
                    risk_stats = {
                        'mean': float(np.mean(risk_arr)),
                        'std': float(np.std(risk_arr)),
                        'min': float(np.min(risk_arr)),
                        'max': float(np.max(risk_arr)),
                        'q25': float(np.percentile(risk_arr, 25)),
                        'q50': float(np.percentile(risk_arr, 50)),
                        'q75': float(np.percentile(risk_arr, 75)),
                        'high_risk_ratio': float(np.sum(risk_arr >= 7) / len(risk_arr)),
                        'critical_ratio': float(np.sum(risk_arr >= 8.5) / len(risk_arr))
                    }

                conf_stats = {}
                if confidences:
                    conf_arr = np.array(confidences)
                    conf_stats = {
                        'mean': float(np.mean(conf_arr)),
                        'std': float(np.std(conf_arr)),
                        'min': float(np.min(conf_arr)),
                        'low_conf_ratio': float(np.sum(conf_arr < 0.5) / len(conf_arr))
                    }

                return {
                    'count': total,
                    'status_distribution': status_counts,
                    'alert_rate': float(high_level_count / total) if total > 0 else 0.0,
                    'high_level_count': high_level_count,
                    'high_level_low_conf_count': high_level_low_conf,
                    'high_level_low_conf_ratio': float(high_level_low_conf / total) if total > 0 else 0.0,
                    'risk_score_stats': risk_stats,
                    'confidence_stats': conf_stats
                }

        except Exception as e:
            logger.error(f"计算预测统计失败: {e}")
            return {}

    def _get_baseline(self, node_type: str, node_id: str) -> Optional[Dict[str, Any]]:
        """获取训练基线数据（来自当前生效模型）"""
        try:
            from app.services.model_registry_service import ModelRegistryService
            registry = ModelRegistryService()
            model_info = registry.get_prediction_model_info(node_type, node_id)

            if not model_info or not model_info.get('baseline_stats'):
                return None

            return {
                'version': model_info['version'],
                'feature_stats': model_info['baseline_stats']
            }
        except Exception as e:
            logger.error(f"获取基线失败: {e}")
            return None

    def _compute_drift_score(
        self,
        current_stats: Dict[str, Any],
        baseline_stats: Dict[str, Any]
    ) -> Tuple[float, Dict[str, Any]]:
        """计算漂移分数，使用PSI (Population Stability Index)"""
        details = {}
        total_psi = 0.0
        weight_sum = 0

        compare_features = ['mean', 'std', 'q25', 'q50', 'q75', 'cv', 'anomaly_ratio', 'volatility']

        for feature in compare_features:
            cur_val = current_stats.get(feature)
            base_val = baseline_stats.get(feature)

            if cur_val is None or base_val is None or base_val == 0:
                continue

            eps = 1e-8
            cur_ratio = (cur_val - base_val) / (abs(base_val) + eps)

            cur_pct = max(eps, min(1 - eps, 0.5 + cur_ratio * 0.5))
            base_pct = 0.5

            psi = (cur_pct - base_pct) * np.log(cur_pct / base_pct + eps)
            psi = abs(float(psi))

            weight = 2.0 if feature in ['mean', 'std', 'cv'] else 1.0
            total_psi += psi * weight
            weight_sum += weight

            details[feature] = {
                'current': cur_val,
                'baseline': base_val,
                'relative_change': cur_ratio,
                'psi': psi
            }

        if current_stats.get('histogram') and baseline_stats.get('histogram'):
            hist_psi = self._compute_histogram_psi(
                current_stats['histogram'],
                baseline_stats['histogram']
            )
            total_psi += hist_psi * 3.0
            weight_sum += 3.0
            details['histogram_psi'] = hist_psi

        final_score = total_psi / weight_sum if weight_sum > 0 else 0.0
        final_score = min(1.0, final_score * 5)

        return final_score, details

    def _compute_histogram_psi(self, current_hist: Dict, baseline_hist: Dict) -> float:
        """计算直方图PSI"""
        cur_counts = np.array(current_hist.get('counts', []))
        base_counts = np.array(baseline_hist.get('counts', []))

        if len(cur_counts) == 0 or len(base_counts) == 0:
            return 0.0

        min_len = min(len(cur_counts), len(base_counts))
        cur_counts = cur_counts[:min_len]
        base_counts = base_counts[:min_len]

        cur_pcts = cur_counts / (cur_counts.sum() + 1e-8)
        base_pcts = base_counts / (base_counts.sum() + 1e-8)

        eps = 1e-8
        cur_pcts = np.clip(cur_pcts, eps, 1)
        base_pcts = np.clip(base_pcts, eps, 1)

        psi = np.sum((cur_pcts - base_pcts) * np.log(cur_pcts / base_pcts))
        return float(abs(psi))

    def _check_prediction_drift(
        self,
        node_type: str,
        node_id: str,
        window_days: int
    ) -> Dict[str, Any]:
        """
        检测预测输出漂移（严格限定到当前节点）

        检测四个维度：
        1. 风险评分分布漂移：当前窗口vs前一窗口的风险均值/高分率变化
        2. 高等级低置信组合：高预警等级但置信度低（模型不确定，可能数据分布变化）
        3. 告警结构突变：告警率突增
        4. 近N天置信度下降
        """
        result = {
            'has_drift': False,
            'drift_score': 0.0,
            'signals': []
        }

        try:
            with get_db() as db:
                if db is None:
                    return result

                if node_type == 'bolt':
                    if node_id.isdigit():
                        nid_filter = PredictionRecord.node_id == str(int(node_id))
                    else:
                        nid_filter = PredictionRecord.node_id == node_id
                else:
                    nid_filter = PredictionRecord.node_id == node_id

                def _query_records(since, until=None):
                    q = db.query(PredictionRecord).filter(
                        PredictionRecord.node_type == node_type,
                        nid_filter,
                        PredictionRecord.prediction_time >= since
                    )
                    if until:
                        q = q.filter(PredictionRecord.prediction_time < until)
                    return q.all()

                now = datetime.now()
                current_since = now - timedelta(days=window_days)
                previous_since = now - timedelta(days=window_days * 2)

                current_records = _query_records(current_since)
                previous_records = _query_records(previous_since, current_since)

                if not current_records:
                    return result

                max_score = 0.0
                signals = []

                # === 信号1: 风险评分分布漂移 ===
                cur_risks = [float(r.risk_score) for r in current_records if r.risk_score is not None]
                prev_risks = [float(r.risk_score) for r in previous_records if r.risk_score is not None]

                if cur_risks and prev_risks:
                    cur_mean = np.mean(cur_risks)
                    prev_mean = np.mean(prev_risks)
                    cur_high_ratio = float(np.sum(np.array(cur_risks) >= 7) / len(cur_risks))
                    prev_high_ratio = float(np.sum(np.array(prev_risks) >= 7) / len(prev_risks))

                    risk_shift = abs(cur_mean - prev_mean)
                    high_ratio_change = cur_high_ratio - prev_high_ratio

                    if risk_shift > 1.5 or high_ratio_change > 0.2:
                        sig_score = min(0.5, risk_shift / 10 + high_ratio_change)
                        signals.append({
                            'type': 'risk_score_distribution_shift',
                            'severity': 'high' if sig_score > 0.3 else 'medium',
                            'current_mean_risk': float(cur_mean),
                            'previous_mean_risk': float(prev_mean),
                            'current_high_risk_ratio': cur_high_ratio,
                            'previous_high_risk_ratio': prev_high_ratio,
                            'score': float(sig_score)
                        })
                        max_score = max(max_score, sig_score)

                # === 信号2: 高等级低置信异常（高风险但模型不确定） ===
                high_level_low_conf = 0
                for r in current_records:
                    if (r.status_code is not None and int(r.status_code) >= 2
                        and r.confidence is not None and float(r.confidence) < 0.55):
                        high_level_low_conf += 1

                if len(current_records) > 0:
                    hlc_ratio = high_level_low_conf / len(current_records)
                    if hlc_ratio > 0.15:
                        sig_score = min(0.4, hlc_ratio * 1.5)
                        signals.append({
                            'type': 'high_level_low_confidence',
                            'severity': 'high' if hlc_ratio > 0.3 else 'medium',
                            'count': high_level_low_conf,
                            'ratio': float(hlc_ratio),
                            'description': '预警等级高但置信度低，可能数据分布变化导致模型不确定',
                            'score': float(sig_score)
                        })
                        max_score = max(max_score, sig_score)

                # === 信号3: 告警率突增 ===
                cur_alert = sum(1 for r in current_records if r.status_code is not None and int(r.status_code) >= 2)
                prev_alert = sum(1 for r in previous_records if r.status_code is not None and int(r.status_code) >= 2)
                cur_alert_rate = cur_alert / len(current_records) if current_records else 0
                prev_alert_rate = prev_alert / len(previous_records) if previous_records else 0

                spike_threshold = self.pred_config.get('warning_spike_threshold', 3.0)
                if previous_records and prev_alert > 0:
                    ratio = cur_alert_rate / max(prev_alert_rate, 0.001)
                    if ratio > spike_threshold or (cur_alert_rate - prev_alert_rate) > 0.3:
                        sig_score = min(0.4, 0.2 + (cur_alert_rate - prev_alert_rate) * 0.5)
                        signals.append({
                            'type': 'alert_rate_spike',
                            'severity': 'high' if ratio > 5 else 'medium',
                            'current_alert_rate': float(cur_alert_rate),
                            'previous_alert_rate': float(prev_alert_rate),
                            'ratio': float(ratio),
                            'score': float(sig_score)
                        })
                        max_score = max(max_score, sig_score)
                elif cur_alert_rate > 0.5 and len(current_records) >= 5:
                    signals.append({
                        'type': 'alert_rate_high',
                        'severity': 'medium',
                        'current_alert_rate': float(cur_alert_rate),
                        'score': 0.2
                    })
                    max_score = max(max_score, 0.2)

                # === 信号4: 置信度持续下降 ===
                cur_confs = [float(r.confidence) for r in current_records if r.confidence is not None]
                prev_confs = [float(r.confidence) for r in previous_records if r.confidence is not None]

                if cur_confs and prev_confs:
                    cur_avg_conf = np.mean(cur_confs)
                    prev_avg_conf = np.mean(prev_confs)
                    drop = prev_avg_conf - cur_avg_conf
                    drop_threshold = self.pred_config.get('confidence_drop_threshold', 0.15)

                    if drop > drop_threshold:
                        sig_score = min(0.35, drop * 2)
                        signals.append({
                            'type': 'confidence_drop',
                            'severity': 'medium',
                            'current_avg_confidence': float(cur_avg_conf),
                            'previous_avg_confidence': float(prev_avg_conf),
                            'drop': float(drop),
                            'score': float(sig_score)
                        })
                        max_score = max(max_score, sig_score)

                result['has_drift'] = max_score > 0.1
                result['drift_score'] = float(max_score)
                result['signals'] = signals
                result['current_window'] = {
                    'count': len(current_records),
                    'alert_rate': float(cur_alert_rate),
                    'high_level_low_conf_count': high_level_low_conf
                }
                result['previous_window'] = {
                    'count': len(previous_records),
                    'alert_rate': float(prev_alert_rate)
                }

        except Exception as e:
            logger.error(f"预测漂移检测失败: {e}")

        return result

    def _classify_drift(self, score: float) -> str:
        """根据分数划分漂移等级"""
        if score < self.thresholds.get('none', 0.1):
            return 'none'
        elif score < self.thresholds.get('mild', 0.2):
            return 'mild'
        elif score < self.thresholds.get('moderate', 0.25):
            return 'moderate'
        else:
            return 'severe'

    def _level_severity(self, level: str) -> int:
        """等级数值化以便比较"""
        return {'none': 0, 'mild': 1, 'moderate': 2, 'severe': 3}.get(level, 0)

    def _trigger_retraining(
        self,
        node_type: str,
        node_id: str,
        drift_level: str,
        drift_score: float,
        window_days: int
    ) -> bool:
        """触发重训任务"""
        try:
            with get_db() as db:
                if db is None:
                    return False

                cool_down = self.config.get('auto_retrain', {}).get('cool_down_hours', 24)
                since = datetime.now() - timedelta(hours=cool_down)

                existing = db.query(RetrainingTask).filter(
                    RetrainingTask.model_type == node_type,
                    RetrainingTask.node_id == node_id,
                    RetrainingTask.created_at >= since,
                    RetrainingTask.status.in_(['pending', 'running'])
                ).first()

                if existing:
                    return False

                task_no = f"RT{datetime.now().strftime('%Y%m%d%H%M%S')}{node_id}"
                priority = 'high' if drift_level == 'severe' else 'medium'

                task = RetrainingTask(
                    task_no=task_no,
                    model_type=node_type,
                    node_id=node_id,
                    trigger_reason='drift',
                    status='pending',
                    priority=priority
                )

                db.add(task)
                db.commit()

                logger.info(f"漂移触发重训任务: {task_no}, level={drift_level}, score={drift_score:.3f}")
                return True

        except Exception as e:
            logger.error(f"触发重训失败: {e}")
            return False

    def _save_record(self, record: DriftMonitor) -> None:
        """保存漂移检测记录"""
        try:
            with get_db() as db:
                if db is None:
                    return
                db.add(record)
                db.commit()
        except Exception as e:
            logger.error(f"保存漂移记录失败: {e}")

    def _get_all_bolt_ids(self) -> List[str]:
        """获取所有螺栓ID"""
        from app.services.training_service import TrainingService
        service = TrainingService()
        return service._get_all_bolt_ids()

    def _get_all_flange_ids(self) -> List[str]:
        """获取所有法兰面ID"""
        from app.services.training_service import TrainingService
        service = TrainingService()
        return service._get_all_flange_ids()

    def _record_to_dict(self, record: DriftMonitor) -> Dict[str, Any]:
        """记录转字典"""
        return {
            'id': record.id,
            'node_type': record.node_type,
            'node_id': record.node_id,
            'window_days': record.window_days,
            'stats_time': record.stats_time.isoformat() if record.stats_time else None,
            'feature_stats': json.loads(record.feature_stats) if record.feature_stats else None,
            'prediction_stats': json.loads(record.prediction_stats) if record.prediction_stats else None,
            'drift_score': record.drift_score,
            'drift_level': record.drift_level,
            'drift_details': json.loads(record.drift_details) if record.drift_details else None,
            'baseline_version': record.baseline_version,
            'triggered_retrain': record.triggered_retrain
        }
