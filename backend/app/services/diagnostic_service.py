"""
诊断报告引擎模块

为螺栓和法兰面生成结构化诊断结果 + 面向运维人员的动态文本摘要。
不使用固定句式硬拼，而是根据实际计算结果组织文本。

使用示例:
    from app.services.diagnostic_service import DiagnosticService

    svc = DiagnosticService()
    report = svc.generate_bolt_report('B001', data=np.array([...]),
                                      status_code=2, confidence=0.83,
                                      risk_score=6.5)
    print(report['text_summary'])
    print(report['structured'])
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
from loguru import logger

from app.utils.config import config
from app.utils.database import (
    get_db, db_manager, BoltData, AbnormalPrediction, DiagnosticReport
)


STATUS_TEXT = {
    0: '正常',
    1: '关注级预警',
    2: '检查级预警',
    3: '紧急级预警',
    4: '故障',
}


class DiagnosticService:
    """
    诊断报告引擎

    报告包含:
        structured_result: 字典，所有数值型证据
        evidence: 证据列表，每条证据包含名称、数值、严重程度、说明
        text_summary: 面向人的文本摘要，根据实际数值动态生成
    """

    def __init__(self):
        self.cfg = config.get('diagnostic', {})
        self.bolt_cfg = self.cfg.get('bolt', {})
        self.flange_cfg = self.cfg.get('flange', {})
        self.recent_window = self.bolt_cfg.get('recent_window', 100)
        self.recent_hours = self.bolt_cfg.get('recent_hours', 24)
        self.thresholds = config.get('risk_assessment.preload_thresholds', {
            'min_normal': 400, 'max_normal': 800,
            'warning_deviation': 0.1, 'critical_deviation': 0.2,
        })

    @staticmethod
    def _parse_ts(t: Any) -> Optional[datetime]:
        """尝试解析时间戳"""
        if isinstance(t, datetime):
            return t
        try:
            import pandas as pd
            return pd.to_datetime(t).to_pydatetime()
        except Exception:
            return None

    def _split_recent_vs_prior(
        self,
        window: np.ndarray,
        timestamps: Optional[List[Any]] = None,
        hours: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        将窗口数据按时间分为"近N小时"和"前N小时"两段。
        无可用时间戳时退化为前半段 vs 后半段。

        Returns:
            (prior_data, recent_data): 前一时间段和近一时间段的数据
        """
        n = len(window)
        if n == 0:
            return np.array([]), np.array([])
        h = hours or self.recent_hours

        # 尝试基于真实时间戳分割
        if timestamps and len(timestamps) == n:
            parsed = [self._parse_ts(t) for t in timestamps]
            valid_pairs = [(v, t) for v, t in zip(window, parsed) if t is not None]
            if len(valid_pairs) >= 4:
                latest = max(t for _, t in valid_pairs)
                recent_cutoff = latest - timedelta(hours=h)
                prior_cutoff = latest - timedelta(hours=h * 2)
                recent_vals = np.array([v for v, t in valid_pairs if t >= recent_cutoff])
                prior_vals = np.array([v for v, t in valid_pairs
                                       if prior_cutoff <= t < recent_cutoff])
                if len(recent_vals) >= 2:
                    if len(prior_vals) < 2:
                        # 前24小时数据不足，用更早的所有数据作为prior
                        prior_vals = np.array([v for v, t in valid_pairs if t < recent_cutoff])
                    if len(prior_vals) >= 2:
                        return prior_vals, recent_vals

        # 退化：按索引对半分
        mid = max(1, n // 2)
        return window[:mid], window[mid:]

    # ==================== 螺栓诊断 ====================

    def generate_bolt_report(
        self,
        bolt_id: str,
        data: np.ndarray,
        status_code: int,
        confidence: float,
        risk_score: float,
        risk_level: str = '',
        diagnosis: str = '',
        recommendations: Optional[List[str]] = None,
        timestamps: Optional[List[Any]] = None,
        model_version_id: Optional[int] = None,
        prediction_id: Optional[int] = None,
        review_task_id: Optional[int] = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """
        生成单个螺栓的诊断报告。
        """
        data = np.asarray(data, dtype=float)
        n = len(data)
        min_normal = self.thresholds.get('min_normal', 400)
        max_normal = self.thresholds.get('max_normal', 800)
        safe_center = (min_normal + max_normal) / 2.0
        safe_half = (max_normal - min_normal) / 2.0

        # 最近 100 条数据
        window = data[-self.recent_window:] if n >= self.recent_window else data
        window_timestamps = None
        if timestamps and len(timestamps) == n:
            window_timestamps = timestamps[-self.recent_window:] if n >= self.recent_window else list(timestamps)

        # 分段对比：优先基于真实时间戳计算近24小时 vs 前24小时；
        # 无时间戳时退化为前半段 vs 后半段近似
        first_half, second_half = self._split_recent_vs_prior(window, window_timestamps)
        mean_first = float(np.mean(first_half)) if len(first_half) else 0.0
        mean_last = float(np.mean(second_half)) if len(second_half) else float(np.mean(window))
        mean_change = mean_last - mean_first
        mean_change_pct = (mean_change / abs(mean_first) * 100.0) if abs(mean_first) > 1e-6 else 0.0

        # 斜率（线性拟合）
        if len(window) >= 2:
            x = np.arange(len(window), dtype=float)
            slope = float(np.polyfit(x, window, 1)[0])
        else:
            slope = 0.0

        # 波动率（前一窗口 vs 最近窗口）
        vol_first = float(np.std(first_half)) if len(first_half) else 0.0
        vol_last = float(np.std(second_half)) if len(second_half) else 0.0
        vol_change = vol_last - vol_first

        # 异常点数量（基于 IQR）
        if len(window) >= 4:
            q25, q75 = np.percentile(window, [25, 75])
            iqr = q75 - q25 if q75 > q25 else (np.std(window) * 2 or 1.0)
            lower = q25 - 1.5 * iqr
            upper = q75 + 1.5 * iqr
            anomaly_count = int(np.sum((window < lower) | (window > upper)))
        else:
            anomaly_count = 0
            lower = upper = 0.0

        # 与安全区间偏差
        current_mean = float(np.mean(window))
        if current_mean < min_normal:
            deviation_ratio = (min_normal - current_mean) / safe_half if safe_half else 0.0
            deviation_direction = 'below'
        elif current_mean > max_normal:
            deviation_ratio = (current_mean - max_normal) / safe_half if safe_half else 0.0
            deviation_direction = 'above'
        else:
            # 在区间内，计算偏离中心的程度
            deviation_ratio = abs(current_mean - safe_center) / safe_half if safe_half else 0.0
            deviation_direction = 'inside'

        # 统计极值
        out_of_range_count = int(np.sum((window < min_normal) | (window > max_normal)))

        # 构建证据
        evidence: List[Dict[str, Any]] = []

        def _add_ev(name: str, value: Any, severity: str, description: str):
            evidence.append({
                'name': name,
                'value': value,
                'severity': severity,  # info / warn / critical
                'description': description,
            })

        _add_ev('最近数据点数', n, 'info',
                f'本次分析共使用 {n} 个预紧力采样点（窗口大小 {self.recent_window}）。')

        mean_status = 'info'
        if window_timestamps and len(first_half) >= 2 and len(second_half) >= 2:
            h = self.recent_hours
            mean_desc = (f'近{h}小时均值 {mean_last:.1f}，前{h}小时均值 {mean_first:.1f} '
                         f'变化 {mean_change:+.1f}（{mean_change_pct:+.1f}%）。')
        else:
            mean_desc = (f'后半段均值 {mean_last:.1f}，相对前半段 {mean_first:.1f} '
                         f'变化 {mean_change:+.1f}（{mean_change_pct:+.1f}%）。')
        if abs(mean_change_pct) > 15:
            mean_status = 'warn'
        if abs(mean_change_pct) > 30:
            mean_status = 'critical'
        _add_ev('近24小时均值变化', round(mean_change, 2), mean_status, mean_desc)

        slope_sev = 'info'
        if abs(slope) > 0.5:
            slope_sev = 'warn'
        if abs(slope) > 2.0:
            slope_sev = 'critical'
        slope_dir = '上升' if slope > 0 else ('下降' if slope < 0 else '基本持平')
        _add_ev('趋势斜率', round(slope, 4), slope_sev,
                f'近窗口线性斜率为 {slope:+.4f}/采样，整体趋势{slope_dir}。')

        vol_sev = 'info'
        if vol_change > vol_first * 0.3 and vol_first > 1e-6:
            vol_sev = 'warn'
        if vol_change > vol_first * 0.8 and vol_first > 1e-6:
            vol_sev = 'critical'
        _add_ev('波动率变化', round(vol_change, 3), vol_sev,
                f'后半段标准差 {vol_last:.2f}，前半段 {vol_first:.2f}，'
                f'波动{"加剧" if vol_change > 0 else "收敛" if vol_change < 0 else "持平"}。')

        anomaly_sev = 'info'
        anomaly_ratio = anomaly_count / max(len(window), 1)
        if anomaly_ratio > 0.05:
            anomaly_sev = 'warn'
        if anomaly_ratio > 0.15:
            anomaly_sev = 'critical'
        _add_ev('异常点数量', anomaly_count, anomaly_sev,
                f'基于 IQR 检测，窗口内异常点 {anomaly_count} 个（占比 {anomaly_ratio:.1%}）。')

        dev_sev = 'info'
        if deviation_direction != 'inside':
            if deviation_ratio > 0.5:
                dev_sev = 'warn'
            if deviation_ratio > 1.0:
                dev_sev = 'critical'
        dev_desc = (f'当前均值 {current_mean:.1f}，相对安全区间 '
                    f'[{min_normal}, {max_normal}]')
        if deviation_direction == 'below':
            dev_desc += f' 偏低 {deviation_ratio:.0%}。'
        elif deviation_direction == 'above':
            dev_desc += f' 偏高 {deviation_ratio:.0%}。'
        else:
            dev_desc += f' 在区间内，距中心偏离 {deviation_ratio:.0%}。'
        _add_ev('安全区间偏差', round(deviation_ratio, 3), dev_sev, dev_desc)

        oor_sev = 'info'
        oor_ratio = out_of_range_count / max(len(window), 1)
        if oor_ratio > 0.05:
            oor_sev = 'warn'
        if oor_ratio > 0.2:
            oor_sev = 'critical'
        _add_ev('越界点数量', out_of_range_count, oor_sev,
                f'超出安全区间的点共 {out_of_range_count} 个（占比 {oor_ratio:.1%}）。')

        # 综合判定理由
        reasons = self._build_bolt_reasons(
            status_code, evidence, current_mean, slope, vol_change,
            anomaly_count, deviation_direction, deviation_ratio
        )

        structured = {
            'node_type': 'bolt',
            'node_id': str(bolt_id),
            'status_code': status_code,
            'status': STATUS_TEXT.get(status_code, '未知'),
            'confidence': float(confidence),
            'risk_score': float(risk_score),
            'risk_level': risk_level,
            'data_points': n,
            'window_size': len(window),
            'mean_recent': round(current_mean, 2),
            'mean_first_half': round(mean_first, 2),
            'mean_second_half': round(mean_last, 2),
            'mean_change_24h': round(mean_change, 2),
            'mean_change_pct': round(mean_change_pct, 2),
            'slope': round(slope, 4),
            'volatility_first': round(vol_first, 3),
            'volatility_last': round(vol_last, 3),
            'volatility_change': round(vol_change, 3),
            'anomaly_count': anomaly_count,
            'anomaly_ratio': round(anomaly_ratio, 4),
            'out_of_range_count': out_of_range_count,
            'deviation_direction': deviation_direction,
            'deviation_ratio': round(deviation_ratio, 3),
            'safe_range': [min_normal, max_normal],
            'model_diagnosis': diagnosis,
            'recommendations': recommendations or [],
            'reasons': reasons,
        }

        text_summary = self._render_bolt_text(structured, evidence)

        report = {
            'node_type': 'bolt',
            'node_id': str(bolt_id),
            'status_code': status_code,
            'structured_result': structured,
            'evidence': evidence,
            'text_summary': text_summary,
            'generated_at': datetime.now().isoformat(),
            'model_version_id': model_version_id,
        }

        if persist and db_manager.is_connected():
            report_id = self._persist_report(
                node_type='bolt', node_id=str(bolt_id),
                status_code=status_code, structured=structured,
                evidence=evidence, text_summary=text_summary,
                model_version_id=model_version_id,
                prediction_id=prediction_id,
                review_task_id=review_task_id,
            )
            report['id'] = report_id
        return report

    # ==================== 法兰面诊断 ====================

    def generate_flange_report(
        self,
        flange_id: str,
        multi_bolt_data: List[np.ndarray],
        status_code: int,
        confidence: float,
        risk_score: float,
        risk_level: str = '',
        attention_weights: Optional[List[float]] = None,
        diagnosis: str = '',
        recommendations: Optional[List[str]] = None,
        model_version_id: Optional[int] = None,
        prediction_id: Optional[int] = None,
        review_task_id: Optional[int] = None,
        bolt_ids: Optional[List[str]] = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """
        生成法兰面诊断报告。
        multi_bolt_data: 每个螺栓的一维预紧力序列。
        """
        bolt_stats = []
        for idx, series in enumerate(multi_bolt_data):
            arr = np.asarray(series, dtype=float)
            if len(arr) == 0:
                continue
            bid = bolt_ids[idx] if bolt_ids and idx < len(bolt_ids) else f'B{idx + 1}'
            bolt_stats.append({
                'bolt_id': bid,
                'index': idx,
                'mean': float(np.mean(arr)),
                'std': float(np.std(arr)),
                'min': float(np.min(arr)),
                'max': float(np.max(arr)),
                'latest': float(arr[-1]),
            })

        bolt_count = len(bolt_stats)
        means = np.array([b['mean'] for b in bolt_stats]) if bolt_stats else np.array([0.0])
        latest = np.array([b['latest'] for b in bolt_stats]) if bolt_stats else np.array([0.0])
        overall_mean = float(np.mean(means)) if bolt_count else 0.0
        inter_bolt_std = float(np.std(means)) if bolt_count else 0.0
        cv = (inter_bolt_std / abs(overall_mean)) if abs(overall_mean) > 1e-6 and bolt_count else 0.0
        imbalance_threshold = self.flange_cfg.get('imbalance_threshold', 0.3)
        is_imbalanced = cv > imbalance_threshold

        # 风险最高的螺栓
        min_normal = self.thresholds.get('min_normal', 400)
        max_normal = self.thresholds.get('max_normal', 800)
        def _risk_score_of(b: Dict[str, Any]) -> float:
            dev = 0.0
            if b['mean'] < min_normal:
                dev += (min_normal - b['mean']) / min_normal
            elif b['mean'] > max_normal:
                dev += (b['mean'] - max_normal) / max_normal
            dev += b['std'] / (abs(b['mean']) + 1e-6) * 0.5
            return dev

        for b in bolt_stats:
            b['risk_deviation'] = round(_risk_score_of(b), 4)
        bolt_stats.sort(key=lambda x: x['risk_deviation'], reverse=True)
        top_n = self.flange_cfg.get('top_risk_bolts', 3)
        top_bolts = bolt_stats[:top_n]

        # 注意力权重排序（如果有）
        attention_ranked = []
        if attention_weights and len(attention_weights) == len(multi_bolt_data):
            indexed = list(enumerate(attention_weights))
            indexed.sort(key=lambda x: x[1], reverse=True)
            for rank, (i, w) in enumerate(indexed[:top_n]):
                bid = bolt_ids[i] if bolt_ids and i < len(bolt_ids) else f'B{i + 1}'
                attention_ranked.append({
                    'bolt_id': bid, 'index': i,
                    'attention_weight': float(w), 'rank': rank + 1
                })

        evidence: List[Dict[str, Any]] = []

        def _add_ev(name, value, severity, description):
            evidence.append({'name': name, 'value': value,
                             'severity': severity, 'description': description})

        _add_ev('参与分析螺栓数', bolt_count, 'info',
                f'本次法兰面分析共覆盖 {bolt_count} 个螺栓的预紧力序列。')

        imb_sev = 'info'
        if is_imbalanced:
            imb_sev = 'warn' if cv < 0.6 else 'critical'
        _add_ev('组内不均衡度', round(cv, 3), imb_sev,
                f'各螺栓均值间变异系数 {cv:.3f}'
                f'（阈值 {imbalance_threshold}），'
                f'{"存在明显不均衡" if is_imbalanced else "整体较为均衡"}。')

        _add_ev('整体均值', round(overall_mean, 2), 'info',
                f'法兰面所有螺栓均值的平均为 {overall_mean:.1f}，'
                f'螺栓间标准差 {inter_bolt_std:.2f}。')

        top_desc_parts = []
        for b in top_bolts:
            top_desc_parts.append(
                f"{b['bolt_id']}(均值{b['mean']:.0f}, 最新{b['latest']:.0f})"
            )
        _add_ev('风险最高螺栓', top_desc_parts, 'warn' if top_bolts else 'info',
                f"风险贡献最高的前 {len(top_bolts)} 个螺栓: "
                + ', '.join(top_desc_parts) if top_desc_parts else '无。')

        if attention_ranked:
            aw_desc = ', '.join(
                [f"{a['bolt_id']}({a['attention_weight']:.2f})" for a in attention_ranked]
            )
            _add_ev('注意力权重Top', aw_desc, 'info',
                    f'模型注意力权重最高的螺栓: {aw_desc}。')

        reasons = self._build_flange_reasons(
            status_code, is_imbalanced, cv, top_bolts, attention_ranked
        )

        structured = {
            'node_type': 'flange',
            'node_id': str(flange_id),
            'status_code': status_code,
            'status': STATUS_TEXT.get(status_code, '未知'),
            'confidence': float(confidence),
            'risk_score': float(risk_score),
            'risk_level': risk_level,
            'bolt_count': bolt_count,
            'overall_mean': round(overall_mean, 2),
            'inter_bolt_std': round(inter_bolt_std, 3),
            'coefficient_of_variation': round(cv, 4),
            'is_imbalanced': is_imbalanced,
            'imbalance_threshold': imbalance_threshold,
            'top_risk_bolts': top_bolts,
            'attention_ranked': attention_ranked,
            'all_bolt_stats': bolt_stats,
            'model_diagnosis': diagnosis,
            'recommendations': recommendations or [],
            'reasons': reasons,
        }

        text_summary = self._render_flange_text(structured, evidence)

        report = {
            'node_type': 'flange',
            'node_id': str(flange_id),
            'status_code': status_code,
            'structured_result': structured,
            'evidence': evidence,
            'text_summary': text_summary,
            'generated_at': datetime.now().isoformat(),
            'model_version_id': model_version_id,
        }

        if persist and db_manager.is_connected():
            report_id = self._persist_report(
                node_type='flange', node_id=str(flange_id),
                status_code=status_code, structured=structured,
                evidence=evidence, text_summary=text_summary,
                model_version_id=model_version_id,
                prediction_id=prediction_id,
                review_task_id=review_task_id,
            )
            report['id'] = report_id
        return report

    # ==================== 理由构建 ====================

    def _build_bolt_reasons(
        self, status_code, evidence, current_mean, slope, vol_change,
        anomaly_count, deviation_direction, deviation_ratio,
    ) -> List[str]:
        reasons = []
        status_text = STATUS_TEXT.get(status_code, '当前状态')

        # 找出证据中的 warn/critical
        critical = [e for e in evidence if e['severity'] == 'critical']
        warn = [e for e in evidence if e['severity'] == 'warn']

        if status_code == 0:
            reasons.append(f'当前判定为{status_text}：各核心指标基本在安全范围内，'
                           '未见持续偏移或显著波动。')
        else:
            reasons.append(f'当前判定为{status_text}，主要依据如下：')
            for e in critical[:3]:
                reasons.append(f'· {e["name"]}：{e["description"]}')
            for e in warn[:3]:
                reasons.append(f'· {e["name"]}：{e["description"]}')
            if not critical and not warn:
                reasons.append('· 模型综合置信度与风险评分得出该等级，'
                               '但单项指标未触发明显阈值，请结合现场情况确认。')
        if deviation_direction != 'inside' and deviation_ratio > 0.3:
            direction = '低于下限' if deviation_direction == 'below' else '高于上限'
            reasons.append(f'当前均值较安全区间{direction}，是判级的重要依据。')
        if abs(slope) > 0.5:
            reasons.append(f'趋势斜率 {slope:+.3f} 表明存在持续{"上升" if slope > 0 else "下降"}趋势。')
        return reasons

    def _build_flange_reasons(
        self, status_code, is_imbalanced, cv, top_bolts, attention_ranked
    ) -> List[str]:
        reasons = []
        status_text = STATUS_TEXT.get(status_code, '当前状态')
        reasons.append(f'法兰面判定为{status_text}。')
        if is_imbalanced:
            reasons.append(f'组内螺栓预紧力离散度较高（CV={cv:.3f}），'
                           '说明受力不均，局部螺栓可能承担了额外载荷。')
        if top_bolts:
            tb = top_bolts[0]
            reasons.append(f'风险贡献最大的螺栓为 {tb["bolt_id"]}'
                           f'（均值 {tb["mean"]:.0f}），其偏移对整体等级影响最大。')
        if attention_ranked:
            aw = attention_ranked[0]
            reasons.append(f'模型注意力主要集中在 {aw["bolt_id"]}'
                           f'（权重 {aw["attention_weight"]:.2f}），'
                           '该螺栓是本次判定的主要依据。')
        if not is_imbalanced and not top_bolts:
            reasons.append('各螺栓状态相对一致，整体等级由综合风险评分决定。')
        return reasons

    # ==================== 文本渲染 ====================

    def _render_bolt_text(self, s: Dict[str, Any], evidence: List[Dict]) -> str:
        lines: List[str] = []
        head = (f'【螺栓 {s["node_id"]} 诊断报告】\n'
                f'当前状态：{s["status"]}（风险评分 {s["risk_score"]:.1f}/10，'
                f'置信度 {s["confidence"]:.0%}）')
        lines.append(head)

        lines.append(f'\n一、数据概况')
        lines.append(f'本次共分析最近 {s["data_points"]} 条预紧力数据，'
                     f'当前均值 {s["mean_recent"]:.1f}，'
                     f'安全区间 [{s["safe_range"][0]}, {s["safe_range"][1]}]。')

        lines.append(f'\n二、关键证据')
        for e in evidence:
            sev_mark = {'info': '—', 'warn': '⚠', 'critical': '‼'}[e['severity']]
            lines.append(f'{sev_mark} {e["name"]}: {e["description"]}')

        lines.append(f'\n三、判定理由')
        for r in s['reasons']:
            lines.append(f'· {r}')

        if s['recommendations']:
            lines.append(f'\n四、建议动作')
            for rec in s['recommendations']:
                lines.append(f'· {rec}')
        if s['model_diagnosis']:
            lines.append(f'\n五、模型诊断')
            lines.append(s['model_diagnosis'])
        return '\n'.join(lines)

    def _render_flange_text(self, s: Dict[str, Any], evidence: List[Dict]) -> str:
        lines: List[str] = []
        head = (f'【法兰面 {s["node_id"]} 诊断报告】\n'
                f'当前状态：{s["status"]}（风险评分 {s["risk_score"]:.1f}/10，'
                f'置信度 {s["confidence"]:.0%}）')
        lines.append(head)

        lines.append(f'\n一、法兰面概况')
        lines.append(f'参与分析螺栓数 {s["bolt_count"]}，整体均值 {s["overall_mean"]:.1f}，'
                     f'螺栓间标准差 {s["inter_bolt_std"]:.2f}，'
                     f'不均衡度 {s["coefficient_of_variation"]:.3f}'
                     f'{"（明显不均衡）" if s["is_imbalanced"] else "（整体均衡）"}。')

        lines.append(f'\n二、关键证据')
        for e in evidence:
            sev_mark = {'info': '—', 'warn': '⚠', 'critical': '‼'}[e['severity']]
            lines.append(f'{sev_mark} {e["name"]}: {e["description"]}')

        lines.append(f'\n三、风险最高螺栓')
        if s['top_risk_bolts']:
            for rank, b in enumerate(s['top_risk_bolts'], 1):
                lines.append(f'{rank}. 螺栓 {b["bolt_id"]}: 均值 {b["mean"]:.0f}, '
                             f'最新 {b["latest"]:.0f}, 标准差 {b["std"]:.1f}, '
                             f'风险偏差 {b["risk_deviation"]:.3f}')
        else:
            lines.append('· 无')

        if s['attention_ranked']:
            lines.append(f'\n四、模型注意力分布')
            for a in s['attention_ranked']:
                lines.append(f'· {a["bolt_id"]}: 权重 {a["attention_weight"]:.3f}')

        lines.append(f'\n五、判定理由')
        for r in s['reasons']:
            lines.append(f'· {r}')

        if s['recommendations']:
            lines.append(f'\n六、建议动作')
            for rec in s['recommendations']:
                lines.append(f'· {rec}')
        return '\n'.join(lines)

    # ==================== 持久化 ====================

    def _persist_report(
        self,
        node_type: str, node_id: str, status_code: int,
        structured: Dict[str, Any], evidence: List[Dict], text_summary: str,
        model_version_id: Optional[int], prediction_id: Optional[int],
        review_task_id: Optional[int],
    ) -> Optional[int]:
        try:
            with get_db() as db:
                if db is None:
                    return None
                rec = DiagnosticReport(
                    node_type=node_type,
                    node_id=node_id,
                    prediction_id=prediction_id,
                    review_task_id=review_task_id,
                    status_code=status_code,
                    structured_result=structured,
                    text_summary=text_summary,
                    evidence=evidence,
                    generated_at=datetime.now(),
                    model_version_id=model_version_id,
                )
                db.add(rec)
                db.flush()
                return rec.id
        except Exception as e:
            logger.error(f"持久化诊断报告失败: {e}")
            return None

    # ==================== 查询 ====================

    def get_report(self, report_id: int) -> Optional[Dict[str, Any]]:
        with get_db() as db:
            if db is None:
                return None
            rec = db.query(DiagnosticReport).filter(
                DiagnosticReport.id == report_id
            ).first()
            if rec is None:
                return None
            return self._report_to_dict(rec)

    def list_reports(
        self,
        node_type: Optional[str] = None,
        node_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        with get_db() as db:
            if db is None:
                return []
            query = db.query(DiagnosticReport)
            if node_type:
                query = query.filter(DiagnosticReport.node_type == node_type)
            if node_id:
                query = query.filter(DiagnosticReport.node_id == str(node_id))
            rows = query.order_by(DiagnosticReport.id.desc()).limit(limit).all()
            return [self._report_to_dict(r) for r in rows]

    @staticmethod
    def _report_to_dict(rec: DiagnosticReport) -> Dict[str, Any]:
        return {
            'id': rec.id,
            'node_type': rec.node_type,
            'node_id': rec.node_id,
            'prediction_id': rec.prediction_id,
            'review_task_id': rec.review_task_id,
            'status_code': rec.status_code,
            'structured_result': rec.structured_result,
            'text_summary': rec.text_summary,
            'evidence': rec.evidence,
            'generated_at': rec.generated_at.isoformat() if rec.generated_at else None,
            'model_version_id': rec.model_version_id,
        }


diagnostic_service = DiagnosticService()
