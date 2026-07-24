"""
诊断报告引擎模块

为螺栓和法兰面预测结果生成详细、可解释的诊断报告。

主要功能:
1. 单螺栓诊断：最近100条数据分析、24小时均值变化、斜率/波动率/异常点统计
2. 法兰面诊断：参与螺栓数、风险最高螺栓、组内不均衡度、影响最大螺栓
3. 动态文本摘要：根据真实计算结果生成面向人的解释
4. 结构化结果 + 自然语言摘要双输出

使用示例:
    from app.services.diagnostic_report_service import DiagnosticReportService

    service = DiagnosticReportService()
    report = service.generate_bolt_report('1001', data, result)
"""

import json
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from loguru import logger

from app.utils.config import config
from app.utils.database import get_db, BoltData, DiagnosticReport


class DiagnosticReportService:
    """
    诊断报告引擎服务类

    生成详细的、可解释的诊断报告，包含结构化数据和自然语言摘要。
    """

    STATUS_LABELS = {
        0: '正常',
        1: '关注级预警',
        2: '检查级预警',
        3: '紧急级预警',
        4: '故障'
    }

    def __init__(self):
        self.config = config.get('diagnostic_report', {})
        self.bolt_config = self.config.get('bolt_analysis', {})
        self.flange_config = self.config.get('flange_analysis', {})
        self.risk_thresholds = config.get('risk_assessment.preload_thresholds', {
            'min_normal': 400,
            'max_normal': 800
        })
        logger.info("诊断报告引擎初始化完成")

    def generate_bolt_report(
        self,
        bolt_id: str,
        data: np.ndarray,
        prediction_result: Dict[str, Any],
        model_version: str = '',
        save: bool = True
    ) -> Dict[str, Any]:
        """
        生成单螺栓诊断报告

        Args:
            bolt_id: 螺栓ID
            data: 预紧力时序数据
            prediction_result: 预测结果
            model_version: 模型版本
            save: 是否保存到数据库

        Returns:
            Dict: 诊断报告
        """
        recent_points = self.bolt_config.get('recent_points', 100)
        slope_window = self.bolt_config.get('slope_window', 10)
        volatility_window = self.bolt_config.get('volatility_window', 20)

        analysis_data = data[-recent_points:] if len(data) > recent_points else data

        basic_stats = self._compute_basic_stats(analysis_data)
        change_24h = self._compute_24h_change(data)
        slope_analysis = self._compute_slope(analysis_data, slope_window)
        volatility_analysis = self._compute_volatility(analysis_data, volatility_window)
        anomaly_points = self._detect_anomalies(analysis_data)
        safety_deviation = self._compute_safety_deviation(analysis_data)

        status_code = prediction_result.get('status_code', 0)
        status = prediction_result.get('status', '正常')
        confidence = prediction_result.get('confidence', 0.0)
        risk_score = prediction_result.get('risk_score', 5.0)

        evidence_points = self._collect_bolt_evidence(
            basic_stats, change_24h, slope_analysis,
            volatility_analysis, anomaly_points, safety_deviation,
            status_code, risk_score
        )

        reasoning = self._determine_primary_reasons(evidence_points, status_code)

        text_summary = self._generate_bolt_text(
            bolt_id, status, status_code, confidence, risk_score,
            basic_stats, change_24h, slope_analysis,
            volatility_analysis, anomaly_points, safety_deviation,
            reasoning
        )

        structured_result = {
            'node_type': 'bolt',
            'node_id': bolt_id,
            'prediction_summary': {
                'status': status,
                'status_code': status_code,
                'confidence': confidence,
                'risk_score': risk_score,
                'risk_level': prediction_result.get('risk_level', '中')
            },
            'data_overview': {
                'total_points': len(data),
                'analyzed_points': len(analysis_data),
                'time_range': basic_stats.get('time_range', ''),
                **basic_stats
            },
            'trend_analysis': {
                '24h_change': change_24h,
                'slope': slope_analysis,
                'volatility': volatility_analysis
            },
            'anomaly_analysis': anomaly_points,
            'safety_assessment': safety_deviation,
            'evidence_points': evidence_points,
            'primary_reasons': reasoning
        }

        report = {
            'node_type': 'bolt',
            'node_id': bolt_id,
            'status': status,
            'status_code': status_code,
            'structured_result': structured_result,
            'text_summary': text_summary,
            'evidence_points': evidence_points,
            'model_version': model_version,
            'generated_at': datetime.now().isoformat()
        }

        if save:
            self._save_report(report, prediction_result.get('record_id'))

        return report

    def generate_flange_report(
        self,
        flange_id: str,
        multi_bolt_data: List[np.ndarray],
        prediction_result: Dict[str, Any],
        bolt_ids: Optional[List[str]] = None,
        attention_weights: Optional[List[float]] = None,
        model_version: str = '',
        save: bool = True
    ) -> Dict[str, Any]:
        """
        生成法兰面诊断报告

        Args:
            flange_id: 法兰面ID
            multi_bolt_data: 多螺栓数据列表
            prediction_result: 预测结果
            bolt_ids: 螺栓ID列表
            attention_weights: 注意力权重
            model_version: 模型版本
            save: 是否保存到数据库

        Returns:
            Dict: 诊断报告
        """
        top_n = self.flange_config.get('top_risk_bolts', 3)
        imbalance_threshold = self.flange_config.get('imbalance_threshold', 0.15)

        bolt_count = len(multi_bolt_data)
        bolt_stats = []

        for i, bolt_data in enumerate(multi_bolt_data):
            bid = bolt_ids[i] if bolt_ids and i < len(bolt_ids) else f'B{i+1}'
            stats = self._compute_bolt_individual_risk(bolt_data, bid)
            if attention_weights and i < len(attention_weights):
                stats['attention_weight'] = float(attention_weights[i])
            bolt_stats.append(stats)

        bolt_stats.sort(key=lambda x: x.get('risk_score', 5), reverse=True)
        top_risk = bolt_stats[:top_n]

        imbalance = self._compute_flange_imbalance(bolt_stats)

        influential_bolts = self._identify_influential_bolts(bolt_stats, top_n)

        group_assessment = self._assess_group_condition(bolt_stats, imbalance)

        status_code = prediction_result.get('status_code', 0)
        status = prediction_result.get('status', '正常')

        evidence_points = self._collect_flange_evidence(
            bolt_count, top_risk, imbalance, influential_bolts,
            group_assessment, status_code
        )

        reasoning = self._determine_flange_reasons(evidence_points, status_code)

        text_summary = self._generate_flange_text(
            flange_id, status, bolt_count, top_risk,
            imbalance, influential_bolts, group_assessment,
            reasoning, prediction_result
        )

        structured_result = {
            'node_type': 'flange',
            'node_id': flange_id,
            'prediction_summary': {
                'status': status,
                'status_code': status_code,
                'confidence': prediction_result.get('confidence', 0),
                'risk_score': prediction_result.get('risk_score', 5),
                'risk_level': prediction_result.get('risk_level', '中')
            },
            'bolt_participation': {
                'total_bolts': bolt_count,
                'active_bolts': sum(1 for b in bolt_stats if b.get('data_points', 0) > 10)
            },
            'top_risk_bolts': top_risk,
            'imbalance_analysis': imbalance,
            'influential_bolts': influential_bolts,
            'group_assessment': group_assessment,
            'evidence_points': evidence_points,
            'primary_reasons': reasoning
        }

        report = {
            'node_type': 'flange',
            'node_id': flange_id,
            'status': status,
            'status_code': status_code,
            'structured_result': structured_result,
            'text_summary': text_summary,
            'evidence_points': evidence_points,
            'model_version': model_version,
            'generated_at': datetime.now().isoformat()
        }

        if save:
            self._save_report(report, prediction_result.get('record_id'))

        return report

    def get_report(self, report_id: int) -> Optional[Dict[str, Any]]:
        """获取已保存的诊断报告"""
        try:
            with get_db() as db:
                if db is None:
                    return None
                record = db.query(DiagnosticReport).filter(DiagnosticReport.id == report_id).first()
                if record:
                    return {
                        'id': record.id,
                        'node_type': record.node_type,
                        'node_id': record.node_id,
                        'report_type': record.report_type,
                        'structured_result': json.loads(record.structured_result) if record.structured_result else None,
                        'text_summary': record.text_summary,
                        'evidence_points': json.loads(record.evidence_points) if record.evidence_points else None,
                        'model_version': record.model_version,
                        'generated_at': record.generated_at.isoformat() if record.generated_at else None
                    }
                return None
        except Exception as e:
            logger.error(f"获取报告失败: {e}")
            return None

    def get_recent_reports(
        self,
        node_type: Optional[str] = None,
        node_id: Optional[str] = None,
        limit: int = 20
    ) -> List[Dict[str, Any]]:
        """获取最近的诊断报告列表"""
        try:
            with get_db() as db:
                if db is None:
                    return []

                query = db.query(DiagnosticReport)
                if node_type:
                    query = query.filter(DiagnosticReport.node_type == node_type)
                if node_id:
                    query = query.filter(DiagnosticReport.node_id == node_id)

                records = query.order_by(DiagnosticReport.generated_at.desc()).limit(limit).all()

                return [{
                    'id': r.id,
                    'node_type': r.node_type,
                    'node_id': r.node_id,
                    'report_type': r.report_type,
                    'text_summary': r.text_summary[:200] if r.text_summary else '',
                    'model_version': r.model_version,
                    'generated_at': r.generated_at.isoformat() if r.generated_at else None
                } for r in records]
        except Exception as e:
            logger.error(f"获取报告列表失败: {e}")
            return []

    def _compute_basic_stats(self, data: np.ndarray) -> Dict[str, Any]:
        """计算基础统计量"""
        if len(data) == 0:
            return {'count': 0}

        return {
            'count': len(data),
            'mean': float(np.mean(data)),
            'std': float(np.std(data)),
            'min': float(np.min(data)),
            'max': float(np.max(data)),
            'median': float(np.median(data)),
            'q25': float(np.percentile(data, 25)),
            'q75': float(np.percentile(data, 75)),
            'range': float(np.max(data) - np.min(data))
        }

    def _compute_24h_change(self, data: np.ndarray) -> Dict[str, Any]:
        """计算24小时变化（假设数据点约1分钟间隔）"""
        if len(data) < 1440:
            recent_24h = data
            earlier = data[:max(1, len(data)//2)]
        else:
            recent_24h = data[-1440:]
            earlier = data[-2880:-1440] if len(data) >= 2880 else data[:1440]

        recent_mean = float(np.mean(recent_24h))
        earlier_mean = float(np.mean(earlier))
        absolute_change = recent_mean - earlier_mean
        relative_change = absolute_change / earlier_mean if earlier_mean != 0 else 0

        trend = 'stable'
        if relative_change > 0.05:
            trend = 'rising'
        elif relative_change < -0.05:
            trend = 'declining'

        return {
            'recent_mean': recent_mean,
            'earlier_mean': earlier_mean,
            'absolute_change': absolute_change,
            'relative_change_pct': relative_change * 100,
            'trend': trend
        }

    def _compute_slope(self, data: np.ndarray, window: int) -> Dict[str, Any]:
        """计算斜率变化趋势"""
        if len(data) < window * 2:
            return {'slope': 0, 'trend': 'insufficient_data'}

        x = np.arange(len(data))
        slope, intercept = np.polyfit(x, data, 1)

        recent_slope = 0.0
        if len(data) >= window:
            x_recent = np.arange(window)
            y_recent = data[-window:]
            recent_slope, _ = np.polyfit(x_recent, y_recent, 1)

        acceleration = recent_slope - slope

        trend = 'stable'
        if abs(slope) > 0.1:
            trend = 'rising' if slope > 0 else 'declining'
        if abs(recent_slope) > abs(slope) * 2:
            trend = 'accelerating_' + trend

        return {
            'overall_slope': float(slope),
            'recent_slope': float(recent_slope),
            'acceleration': float(acceleration),
            'trend': trend,
            'direction': 'up' if slope > 0 else 'down' if slope < 0 else 'flat'
        }

    def _compute_volatility(self, data: np.ndarray, window: int) -> Dict[str, Any]:
        """计算波动率变化"""
        if len(data) < window:
            return {'volatility_ratio': 1.0, 'level': 'normal'}

        overall_std = float(np.std(data))

        recent = data[-window:]
        recent_std = float(np.std(recent))

        volatility_ratio = recent_std / overall_std if overall_std > 0 else 1.0

        level = 'normal'
        if volatility_ratio > 2.0:
            level = 'significantly_increased'
        elif volatility_ratio > 1.5:
            level = 'increased'
        elif volatility_ratio < 0.5:
            level = 'decreased'

        mean_abs_diff = float(np.mean(np.abs(np.diff(data))))

        return {
            'overall_std': overall_std,
            'recent_std': recent_std,
            'volatility_ratio': volatility_ratio,
            'level': level,
            'mean_step_change': mean_abs_diff
        }

    def _detect_anomalies(self, data: np.ndarray) -> Dict[str, Any]:
        """检测异常点"""
        mean_val = np.mean(data)
        std_val = np.std(data)

        z_scores = np.abs((data - mean_val) / (std_val + 1e-8))
        anomaly_mask = z_scores > 3

        anomaly_count = int(np.sum(anomaly_mask))
        anomaly_ratio = anomaly_count / len(data) if len(data) > 0 else 0

        sudden_changes = 0
        if len(data) > 1:
            diffs = np.abs(np.diff(data))
            mean_diff = np.mean(diffs)
            sudden_changes = int(np.sum(diffs > mean_diff * 5))

        anomaly_values = data[anomaly_mask].tolist() if anomaly_count > 0 else []

        severity = 'normal'
        if anomaly_ratio > 0.1 or sudden_changes > 5:
            severity = 'severe'
        elif anomaly_ratio > 0.05 or sudden_changes > 2:
            severity = 'moderate'
        elif anomaly_count > 0:
            severity = 'mild'

        return {
            'anomaly_count': anomaly_count,
            'anomaly_ratio': float(anomaly_ratio),
            'sudden_change_count': sudden_changes,
            'anomaly_values_sample': anomaly_values[:5],
            'severity': severity
        }

    def _compute_safety_deviation(self, data: np.ndarray) -> Dict[str, Any]:
        """计算与安全区间的偏差"""
        min_normal = self.risk_thresholds.get('min_normal', 400)
        max_normal = self.risk_thresholds.get('max_normal', 800)

        mean_val = float(np.mean(data))
        min_val = float(np.min(data))
        max_val = float(np.max(data))

        below_min_ratio = float(np.sum(data < min_normal) / len(data))
        above_max_ratio = float(np.sum(data > max_normal) / len(data))

        deviation_from_low = max(0, min_normal - mean_val)
        deviation_from_high = max(0, mean_val - max_normal)

        overall_deviation_pct = 0.0
        if mean_val < min_normal:
            overall_deviation_pct = (min_normal - mean_val) / min_normal * 100
        elif mean_val > max_normal:
            overall_deviation_pct = (mean_val - max_normal) / max_normal * 100

        status = 'within_range'
        if below_min_ratio > 0.5:
            status = 'predominantly_below'
        elif above_max_ratio > 0.5:
            status = 'predominantly_above'
        elif below_min_ratio > 0.1 or above_max_ratio > 0.1:
            status = 'partial_out_of_range'

        return {
            'mean_value': mean_val,
            'safe_range': [min_normal, max_normal],
            'below_min_ratio': below_min_ratio,
            'above_max_ratio': above_max_ratio,
            'deviation_percentage': overall_deviation_pct,
            'status': status
        }

    def _compute_bolt_individual_risk(self, data, bolt_id: str) -> Dict[str, Any]:
        """计算单个螺栓在法兰面中的风险"""
        arr = np.asarray(data, dtype=float)
        if len(arr) == 0:
            return {'bolt_id': bolt_id, 'risk_score': 0, 'data_points': 0}

        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr))

        min_normal = self.risk_thresholds.get('min_normal', 400)
        max_normal = self.risk_thresholds.get('max_normal', 800)

        deviation = 0
        if mean_val < min_normal:
            deviation = (min_normal - mean_val) / min_normal
        elif mean_val > max_normal:
            deviation = (mean_val - max_normal) / max_normal

        cv = std_val / mean_val if mean_val > 0 else 0

        risk_score = min(10, deviation * 10 + cv * 5 + 5)

        return {
            'bolt_id': bolt_id,
            'mean': mean_val,
            'std': std_val,
            'cv': float(cv),
            'deviation': float(deviation),
            'risk_score': float(risk_score),
            'data_points': len(arr)
        }

    def _compute_flange_imbalance(self, bolt_stats: List[Dict]) -> Dict[str, Any]:
        """计算法兰面螺栓受力不均衡度"""
        if not bolt_stats:
            return {'imbalance_ratio': 0, 'level': 'unknown'}

        means = [b.get('mean', 0) for b in bolt_stats if b.get('data_points', 0) > 0]

        if len(means) < 2:
            return {'imbalance_ratio': 0, 'level': 'insufficient_data'}

        mean_of_means = float(np.mean(means))
        std_of_means = float(np.std(means))

        imbalance_ratio = std_of_means / mean_of_means if mean_of_means > 0 else 0

        min_mean = float(np.min(means))
        max_mean = float(np.max(means))
        max_diff_ratio = (max_mean - min_mean) / mean_of_means if mean_of_means > 0 else 0

        level = 'balanced'
        threshold = self.flange_config.get('imbalance_threshold', 0.15)
        if imbalance_ratio > threshold * 2 or max_diff_ratio > 0.3:
            level = 'severely_imbalanced'
        elif imbalance_ratio > threshold:
            level = 'moderately_imbalanced'
        elif imbalance_ratio > threshold * 0.5:
            level = 'slightly_imbalanced'

        min_bolt = next((b['bolt_id'] for b in bolt_stats if abs(b.get('mean', 0) - min_mean) < 0.01), '')
        max_bolt = next((b['bolt_id'] for b in bolt_stats if abs(b.get('mean', 0) - max_mean) < 0.01), '')

        return {
            'imbalance_ratio': float(imbalance_ratio),
            'max_difference_ratio': float(max_diff_ratio),
            'min_bolt': min_bolt,
            'max_bolt': max_bolt,
            'level': level
        }

    def _identify_influential_bolts(self, bolt_stats: List[Dict], top_n: int) -> List[Dict]:
        """识别对整体判断影响最大的螺栓"""
        scored = []
        for b in bolt_stats:
            score = b.get('risk_score', 5)
            attention = b.get('attention_weight', 0)
            if attention > 0:
                score = score * 0.5 + attention * 10 * 0.5
            scored.append({**b, 'influence_score': score})

        scored.sort(key=lambda x: x['influence_score'], reverse=True)
        return scored[:top_n]

    def _assess_group_condition(self, bolt_stats: List[Dict], imbalance: Dict) -> Dict[str, Any]:
        """评估螺栓组整体状况"""
        active = [b for b in bolt_stats if b.get('data_points', 0) > 10]
        high_risk_count = sum(1 for b in active if b.get('risk_score', 5) >= 7)
        medium_risk_count = sum(1 for b in active if 5 <= b.get('risk_score', 5) < 7)

        total = len(active) if active else 1

        assessment = 'healthy'
        if high_risk_count >= total * 0.3 or imbalance.get('level') == 'severely_imbalanced':
            assessment = 'critical'
        elif high_risk_count > 0 or imbalance.get('level') == 'moderately_imbalanced':
            assessment = 'degraded'
        elif medium_risk_count > 0 or imbalance.get('level') == 'slightly_imbalanced':
            assessment = 'warning'

        return {
            'active_bolts': len(active),
            'high_risk_count': high_risk_count,
            'medium_risk_count': medium_risk_count,
            'assessment': assessment
        }

    def _collect_bolt_evidence(
        self,
        basic_stats: Dict,
        change_24h: Dict,
        slope: Dict,
        volatility: Dict,
        anomalies: Dict,
        safety: Dict,
        status_code: int,
        risk_score: float
    ) -> List[Dict[str, Any]]:
        """收集诊断证据点"""
        evidence = []

        if safety.get('status') != 'within_range':
            evidence.append({
                'type': 'safety_deviation',
                'severity': 'high' if safety.get('deviation_percentage', 0) > 10 else 'medium',
                'description': f"均值{basic_stats.get('mean', 0):.1f}，安全区间{safety.get('safe_range', [])}，偏差{safety.get('deviation_percentage', 0):.1f}%",
                'contribution': min(3, safety.get('deviation_percentage', 0) / 10)
            })

        if change_24h.get('trend') != 'stable':
            direction = '上升' if change_24h.get('trend') == 'rising' else '下降'
            evidence.append({
                'type': 'trend_change',
                'severity': 'medium',
                'description': f"近24小时均值{direction}{abs(change_24h.get('relative_change_pct', 0)):.1f}%",
                'contribution': abs(change_24h.get('relative_change_pct', 0)) / 20
            })

        if volatility.get('level') in ('increased', 'significantly_increased'):
            evidence.append({
                'type': 'volatility',
                'severity': 'high' if volatility.get('level') == 'significantly_increased' else 'medium',
                'description': f"近期波动率上升为原来的{volatility.get('volatility_ratio', 1):.1f}倍",
                'contribution': volatility.get('volatility_ratio', 1) - 1
            })

        if anomalies.get('anomaly_count', 0) > 0:
            evidence.append({
                'type': 'anomaly_points',
                'severity': 'high' if anomalies.get('severity') == 'severe' else 'medium' if anomalies.get('severity') == 'moderate' else 'low',
                'description': f"检测到{anomalies.get('anomaly_count', 0)}个异常点，{anomalies.get('sudden_change_count', 0)}次突变",
                'contribution': anomalies.get('anomaly_ratio', 0) * 5
            })

        if slope.get('trend', 'stable') != 'stable':
            evidence.append({
                'type': 'slope',
                'severity': 'medium',
                'description': f"整体趋势{slope.get('direction')}，近期斜率{slope.get('recent_slope', 0):.3f}",
                'contribution': abs(slope.get('recent_slope', 0)) * 2
            })

        return evidence

    def _collect_flange_evidence(
        self,
        bolt_count: int,
        top_risk: List[Dict],
        imbalance: Dict,
        influential: List[Dict],
        group: Dict,
        status_code: int
    ) -> List[Dict[str, Any]]:
        """收集法兰面诊断证据点"""
        evidence = []

        if imbalance.get('level') != 'balanced':
            severity_map = {
                'severely_imbalanced': 'high',
                'moderately_imbalanced': 'medium',
                'slightly_imbalanced': 'low'
            }
            evidence.append({
                'type': 'imbalance',
                'severity': severity_map.get(imbalance.get('level'), 'low'),
                'description': f"螺栓受力不均衡（不均衡度{imbalance.get('imbalance_ratio', 0):.2f}），{imbalance.get('min_bolt', '')}最低，{imbalance.get('max_bolt', '')}最高",
                'contribution': imbalance.get('imbalance_ratio', 0) * 3
            })

        if top_risk:
            high_risk_names = [b['bolt_id'] for b in top_risk if b.get('risk_score', 0) >= 7]
            if high_risk_names:
                evidence.append({
                    'type': 'high_risk_bolts',
                    'severity': 'high',
                    'description': f"高风险螺栓: {', '.join(high_risk_names)}",
                    'contribution': len(high_risk_names) * 1.5
                })

        if group.get('assessment') in ('critical', 'degraded'):
            evidence.append({
                'type': 'group_condition',
                'severity': 'high' if group.get('assessment') == 'critical' else 'medium',
                'description': f"螺栓组整体状况: {group.get('assessment')}，{group.get('high_risk_count', 0)}个高风险",
                'contribution': 2.0
            })

        if influential and influential[0].get('attention_weight', 0) > 0.5:
            evidence.append({
                'type': 'attention_focus',
                'severity': 'medium',
                'description': f"模型注意力集中在{influential[0]['bolt_id']}（权重{influential[0].get('attention_weight', 0):.2f}）",
                'contribution': influential[0].get('attention_weight', 0) * 2
            })

        return evidence

    def _determine_primary_reasons(self, evidence: List[Dict], status_code: int) -> List[str]:
        """确定主要诊断原因"""
        if not evidence:
            if status_code == 0:
                return ['各项指标均在正常范围']
            return ['综合判断']

        sorted_evidence = sorted(evidence, key=lambda x: x.get('contribution', 0), reverse=True)
        reasons = []
        for e in sorted_evidence[:3]:
            reasons.append(e.get('description', ''))
        return reasons

    def _determine_flange_reasons(self, evidence: List[Dict], status_code: int) -> List[str]:
        """确定法兰面主要诊断原因"""
        return self._determine_primary_reasons(evidence, status_code)

    def _generate_bolt_text(
        self,
        bolt_id: str,
        status: str,
        status_code: int,
        confidence: float,
        risk_score: float,
        basic_stats: Dict,
        change_24h: Dict,
        slope: Dict,
        volatility: Dict,
        anomalies: Dict,
        safety: Dict,
        reasons: List[str]
    ) -> str:
        """生成螺栓诊断自然语言摘要"""
        parts = []

        parts.append(f"螺栓 {bolt_id} 当前状态判定为【{status}】，置信度 {confidence:.1%}，风险评分 {risk_score:.1f}/10。")

        mean_val = basic_stats.get('mean', 0)
        parts.append(f"最近分析的 {basic_stats.get('count', 0)} 个数据点，预紧力均值为 {mean_val:.1f}，"
                    f"波动范围 {basic_stats.get('min', 0):.1f} ~ {basic_stats.get('max', 0):.1f}。")

        if safety.get('status') != 'within_range':
            min_n, max_n = safety.get('safe_range', [400, 800])
            if mean_val < min_n:
                parts.append(f"当前均值低于安全下限 {min_n}，偏差 {safety.get('deviation_percentage', 0):.1f}%，"
                           f"有 {safety.get('below_min_ratio', 0):.1%} 的数据点处于安全区间以下。")
            elif mean_val > max_n:
                parts.append(f"当前均值高于安全上限 {max_n}，偏差 {safety.get('deviation_percentage', 0):.1f}%，"
                           f"有 {safety.get('above_max_ratio', 0):.1%} 的数据点超出安全上限。")
        else:
            parts.append(f"均值处于安全区间（{self.risk_thresholds.get('min_normal', 400)}-{self.risk_thresholds.get('max_normal', 800)}）内。")

        trend_desc = {
            'rising': '近24小时呈上升趋势',
            'declining': '近24小时呈下降趋势',
            'stable': '近24小时保持稳定'
        }
        parts.append(f"{trend_desc.get(change_24h.get('trend', 'stable'), '')}，"
                    f"均值变化 {change_24h.get('relative_change_pct', 0):+.1f}%。")

        if volatility.get('level') == 'significantly_increased':
            parts.append(f"近期波动率显著上升，为历史水平的 {volatility.get('volatility_ratio', 1):.1f} 倍，"
                       "表明预紧力正经历较大幅度的不稳定波动。")
        elif volatility.get('level') == 'increased':
            parts.append(f"近期波动率有所上升（{volatility.get('volatility_ratio', 1):.1f}倍），需关注。")

        if anomalies.get('anomaly_count', 0) > 0:
            parts.append(f"检测到 {anomalies.get('anomaly_count', 0)} 个统计异常点"
                       f"及 {anomalies.get('sudden_change_count', 0)} 次明显突变。")

        if slope.get('direction') != 'flat' and abs(slope.get('overall_slope', 0)) > 0.05:
            direction_text = '持续下降' if slope.get('direction') == 'down' else '持续上升'
            parts.append(f"长期趋势{direction_text}，"
                       f"近期斜率{'加快' if abs(slope.get('recent_slope', 0)) > abs(slope.get('overall_slope', 0)) else '放缓'}。")

        parts.append("")
        parts.append("主要判定依据：")
        for i, reason in enumerate(reasons, 1):
            parts.append(f"  {i}. {reason}")

        if status_code >= 2:
            parts.append("")
            parts.append("建议：结合现场情况尽快安排检查，重点关注上述异常指标。")

        return '\n'.join(parts)

    def _generate_flange_text(
        self,
        flange_id: str,
        status: str,
        bolt_count: int,
        top_risk: List[Dict],
        imbalance: Dict,
        influential: List[Dict],
        group: Dict,
        reasons: List[str],
        prediction_result: Dict
    ) -> str:
        """生成法兰面诊断自然语言摘要"""
        parts = []

        confidence = prediction_result.get('confidence', 0)
        risk_score = prediction_result.get('risk_score', 5)

        parts.append(f"法兰面 {flange_id} 当前状态判定为【{status}】，置信度 {confidence:.1%}，风险评分 {risk_score:.1f}/10。")

        active_count = group.get('active_bolts', bolt_count)
        parts.append(f"本次分析涉及 {bolt_count} 个螺栓，其中 {active_count} 个有足够数据参与评估。")

        if top_risk:
            parts.append("")
            parts.append("风险最高的螺栓：")
            for b in top_risk:
                att_weight = b.get('attention_weight')
                att_str = f", 注意力权重 {att_weight:.2f}" if att_weight is not None else ""
                parts.append(f"  - {b['bolt_id']}: 均值 {b.get('mean', 0):.1f}, "
                           f"风险评分 {b.get('risk_score', 0):.1f}/10{att_str}")

        imbalance_level = imbalance.get('level', 'balanced')
        if imbalance_level != 'balanced':
            level_text = {
                'severely_imbalanced': '严重不均衡',
                'moderately_imbalanced': '明显不均衡',
                'slightly_imbalanced': '轻微不均衡'
            }
            parts.append("")
            parts.append(f"螺栓组受力{level_text.get(imbalance_level, '')}（不均衡系数 {imbalance.get('imbalance_ratio', 0):.2f}），"
                       f"{imbalance.get('min_bolt', '')} 预紧力最低，{imbalance.get('max_bolt', '')} 最高，"
                       f"最大差异 {imbalance.get('max_difference_ratio', 0):.1%}。")
        else:
            parts.append("螺栓组受力基本均衡。")

        if influential:
            parts.append("")
            parts.append(f"对本次整体判定影响最大的是 {influential[0]['bolt_id']}。")

        parts.append("")
        parts.append("主要判定依据：")
        for i, reason in enumerate(reasons, 1):
            parts.append(f"  {i}. {reason}")

        high_risk = group.get('high_risk_count', 0)
        flange_status_code = prediction_result.get('status_code', 0)
        if high_risk > 0 and flange_status_code >= 2:
            parts.append("")
            parts.append(f"建议：有 {high_risk} 个螺栓处于高风险状态，建议优先检查上述高风险螺栓及整体密封性。")

        return '\n'.join(parts)

    def _save_report(self, report: Dict[str, Any], prediction_id: Optional[int]) -> None:
        """保存诊断报告到数据库"""
        try:
            with get_db() as db:
                if db is None:
                    return

                record = DiagnosticReport(
                    node_type=report['node_type'],
                    node_id=report['node_id'],
                    prediction_id=prediction_id,
                    report_type=report['node_type'],
                    structured_result=json.dumps(report['structured_result'], ensure_ascii=False, default=str),
                    text_summary=report['text_summary'],
                    evidence_points=json.dumps(report['evidence_points'], ensure_ascii=False, default=str),
                    model_version=report.get('model_version', ''),
                    generated_at=datetime.now()
                )

                db.add(record)
                db.commit()
                report['report_id'] = record.id

        except Exception as e:
            logger.error(f"保存诊断报告失败: {e}")
