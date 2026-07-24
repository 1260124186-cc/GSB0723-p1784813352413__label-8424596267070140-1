"""
诊断报告引擎模块

将“状态=检查级预警，建议加强巡检”这类粗粒度结论，升级为带证据链的
结构化诊断报告 + 面向人的动态文本摘要。

主要功能:
1. 螺栓诊断：近100条数据概况、近24小时均值/斜率/波动率变化、异常点数量、
   与安全区间偏差、判级依据
2. 法兰面诊断：参与螺栓数、风险最高的几个螺栓、组内不均衡、影响最大的螺栓
3. 结构化证据 + 根据真实计算结果动态生成的文本摘要
4. 诊断报告持久化（数据库不可用时自动降级，仅返回内存结果）

设计说明:
- 计算核心为纯 numpy 静态方法（build_bolt_evidence / build_flange_evidence），
  不依赖数据库与深度学习框架，便于单元测试与被预测主链路直接调用。
- 服务类负责组织证据、拼装文本、可选持久化。

使用示例:
    from app.services.diagnosis_service import DiagnosisService

    service = DiagnosisService()
    report = service.diagnose_bolt('1001', data, status_code=2,
                                   confidence=0.66, risk_score=4.2)
    print(report['summary_text'])
"""

import json
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Any

from loguru import logger

from app.utils.config import config

# 状态标签映射（与 app.models.bolt_lstm.STATUS_LABELS 保持一致，
# 此处本地定义以避免诊断引擎强依赖深度学习框架）
STATUS_LABELS = {
    0: '正常',
    1: '关注级预警',
    2: '检查级预警',
    3: '紧急级预警',
    4: '故障'
}


class DiagnosisService:
    """
    诊断报告引擎服务类

    Attributes:
        recent_window: 参与螺栓概况的最近数据条数
        short_window: 近“短时”窗口点数（近24小时近似）
        thresholds: 预紧力安全区间阈值
        imbalance_gap: 法兰面组内不均衡判定阈值
    """

    def __init__(self):
        diag_cfg = config.get('diagnosis', {}) or {}
        self.recent_window = diag_cfg.get('recent_window', 100)
        self.short_window = diag_cfg.get('short_window', 24)
        self.imbalance_gap = diag_cfg.get('imbalance_score_gap', 3.0)
        self.thresholds = config.get('risk_assessment.preload_thresholds', {
            'min_normal': 400,
            'max_normal': 800,
            'warning_deviation': 0.1,
            'critical_deviation': 0.2
        })
        logger.info("诊断报告引擎初始化完成")

    # ==================== 纯计算核心（可独立测试） ====================

    @staticmethod
    def _slope(values: np.ndarray) -> float:
        """计算序列的线性斜率（每步变化量）"""
        if len(values) < 2:
            return 0.0
        x = np.arange(len(values))
        try:
            coeffs = np.polyfit(x, values, 1)
            return float(coeffs[0])
        except Exception:
            return 0.0

    @staticmethod
    def _volatility(values: np.ndarray) -> float:
        """计算波动率（变异系数）"""
        if len(values) == 0:
            return 0.0
        mean = float(np.mean(values))
        if abs(mean) < 1e-6:
            return float(np.std(values))
        return float(np.std(values) / abs(mean))

    @staticmethod
    def _count_anomalies(values: np.ndarray, z_thresh: float = 3.0) -> int:
        """基于 z-score 统计异常点数量"""
        if len(values) < 3:
            return 0
        mean = float(np.mean(values))
        std = float(np.std(values))
        if std < 1e-9:
            return 0
        z = np.abs((values - mean) / std)
        return int(np.sum(z > z_thresh))

    def build_bolt_evidence(
        self,
        data: np.ndarray,
        status_code: int,
        confidence: float,
        risk_score: float
    ) -> Dict[str, Any]:
        """
        构建单螺栓诊断证据（纯计算，不依赖DB）

        Args:
            data: 预紧力时序数据（原始，未归一化）
            status_code: 预测状态码
            confidence: 置信度
            risk_score: 风险评分(1-10)

        Returns:
            Dict: 结构化证据
        """
        data = np.asarray(data, dtype=float)
        data = data[~np.isnan(data)]
        n = len(data)

        min_normal = self.thresholds.get('min_normal', 400)
        max_normal = self.thresholds.get('max_normal', 800)

        if n == 0:
            return {
                'data_points': 0,
                'insufficient_data': True,
                'status_code': status_code,
                'status': STATUS_LABELS.get(status_code, '未知')
            }

        recent = data[-self.recent_window:]
        # 近“短时”窗口 vs 之前窗口，用于比较近24小时的变化
        short = data[-self.short_window:]
        prev = data[-2 * self.short_window:-self.short_window] \
            if n >= 2 * self.short_window else data[:-len(short)] if n > len(short) else short

        short_mean = float(np.mean(short))
        prev_mean = float(np.mean(prev)) if len(prev) > 0 else short_mean

        short_vol = self._volatility(short)
        prev_vol = self._volatility(prev) if len(prev) > 0 else short_vol

        short_slope = self._slope(short)
        prev_slope = self._slope(prev) if len(prev) > 0 else short_slope

        # 与安全区间偏差
        recent_mean = float(np.mean(recent))
        if recent_mean < min_normal:
            deviation = recent_mean - min_normal
            deviation_ratio = deviation / min_normal
            side = 'below'
        elif recent_mean > max_normal:
            deviation = recent_mean - max_normal
            deviation_ratio = deviation / max_normal
            side = 'above'
        else:
            deviation = 0.0
            deviation_ratio = 0.0
            side = 'within'

        anomaly_count = self._count_anomalies(recent)

        evidence = {
            'data_points': n,
            'insufficient_data': n < 10,
            'status_code': status_code,
            'status': STATUS_LABELS.get(status_code, '未知'),
            'confidence': round(float(confidence), 4),
            'risk_score': round(float(risk_score), 2),
            'recent_overview': {
                'count': len(recent),
                'mean': round(recent_mean, 2),
                'std': round(float(np.std(recent)), 2),
                'min': round(float(np.min(recent)), 2),
                'max': round(float(np.max(recent)), 2),
            },
            'mean_change_24h': {
                'recent_mean': round(short_mean, 2),
                'previous_mean': round(prev_mean, 2),
                'delta': round(short_mean - prev_mean, 2),
                'delta_ratio': round((short_mean - prev_mean) / (abs(prev_mean) + 1e-6), 4),
            },
            'slope_change': {
                'recent_slope': round(short_slope, 4),
                'previous_slope': round(prev_slope, 4),
                'delta': round(short_slope - prev_slope, 4),
            },
            'volatility_change': {
                'recent_volatility': round(short_vol, 4),
                'previous_volatility': round(prev_vol, 4),
                'delta': round(short_vol - prev_vol, 4),
            },
            'anomaly_count': anomaly_count,
            'safe_range': {
                'min_normal': min_normal,
                'max_normal': max_normal,
                'side': side,
                'deviation': round(deviation, 2),
                'deviation_ratio': round(deviation_ratio, 4),
            },
        }

        evidence['reasons'] = self._bolt_reasons(evidence)
        return evidence

    def _bolt_reasons(self, ev: Dict[str, Any]) -> List[str]:
        """根据证据推导“为何判成该等级”的依据列表（动态）"""
        reasons: List[str] = []
        safe = ev['safe_range']
        if safe['side'] == 'below':
            reasons.append(
                f"近{ev['recent_overview']['count']}条均值{ev['recent_overview']['mean']}"
                f"低于安全下限{safe['min_normal']}，偏差{abs(safe['deviation'])}"
                f"（{abs(safe['deviation_ratio']) * 100:.1f}%）")
        elif safe['side'] == 'above':
            reasons.append(
                f"近{ev['recent_overview']['count']}条均值{ev['recent_overview']['mean']}"
                f"高于安全上限{safe['max_normal']}，偏差{safe['deviation']}"
                f"（{safe['deviation_ratio'] * 100:.1f}%）")

        mc = ev['mean_change_24h']
        if abs(mc['delta_ratio']) >= 0.05:
            trend = "下降" if mc['delta'] < 0 else "上升"
            reasons.append(
                f"近24小时均值较前一窗口{trend}{abs(mc['delta'])}"
                f"（{abs(mc['delta_ratio']) * 100:.1f}%），存在持续变化")

        vc = ev['volatility_change']
        if vc['delta'] >= 0.02:
            reasons.append(
                f"波动率由{vc['previous_volatility']}升至{vc['recent_volatility']}，稳定性下降")

        sc = ev['slope_change']
        if abs(sc['recent_slope']) >= 0.5 and abs(sc['recent_slope']) > abs(sc['previous_slope']):
            direction = "加速衰减" if sc['recent_slope'] < 0 else "加速上升"
            reasons.append(f"近窗口斜率{sc['recent_slope']}，呈{direction}趋势")

        if ev['anomaly_count'] > 0:
            reasons.append(f"近窗口检出{ev['anomaly_count']}个离群点")

        if ev.get('confidence', 1.0) < 0.7:
            reasons.append(
                f"模型置信度仅{ev['confidence'] * 100:.1f}%，可能为短时波动，建议人工复核")

        if not reasons:
            reasons.append("各项指标均处于正常范围，未见明显异常特征")
        return reasons

    def build_flange_evidence(
        self,
        multi_bolt_data: List[np.ndarray],
        status_code: int,
        confidence: float,
        risk_score: float,
        bolt_ids: Optional[List[str]] = None,
        attention_weights: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        构建法兰面诊断证据（纯计算，不依赖DB）

        Args:
            multi_bolt_data: 各螺栓预紧力序列
            status_code: 法兰面预测状态码
            confidence: 置信度
            risk_score: 法兰面风险评分
            bolt_ids: 螺栓ID列表（可选）
            attention_weights: 模型注意力权重（可选，用于识别影响最大的螺栓）

        Returns:
            Dict: 结构化证据
        """
        bolts = [np.asarray(b, dtype=float) for b in multi_bolt_data]
        bolts = [b[~np.isnan(b)] for b in bolts]
        bolts = [b for b in bolts if len(b) > 0]
        bolt_count = len(bolts)

        if bolt_count == 0:
            return {
                'bolt_count': 0,
                'insufficient_data': True,
                'status_code': status_code,
                'status': STATUS_LABELS.get(status_code, '未知')
            }

        min_normal = self.thresholds.get('min_normal', 400)
        max_normal = self.thresholds.get('max_normal', 800)
        center = (min_normal + max_normal) / 2.0
        half = (max_normal - min_normal) / 2.0 or 1.0

        # 逐螺栓评分（偏离中心 + 波动）：0-10，越大风险越高
        per_bolt = []
        for i, b in enumerate(bolts):
            mean = float(np.mean(b))
            dev_ratio = abs(mean - center) / half
            vol = self._volatility(b)
            # 综合成 0-10 的螺栓风险分
            score = float(np.clip(dev_ratio * 6 + vol * 20, 0, 10))
            bolt_id = bolt_ids[i] if bolt_ids and i < len(bolt_ids) else f"#{i + 1}"
            per_bolt.append({
                'bolt_id': bolt_id,
                'index': i,
                'mean': round(mean, 2),
                'volatility': round(vol, 4),
                'deviation_ratio': round(dev_ratio, 4),
                'bolt_risk': round(score, 2),
            })

        scores = np.array([p['bolt_risk'] for p in per_bolt])
        top_risky = sorted(per_bolt, key=lambda p: p['bolt_risk'], reverse=True)[:3]

        score_gap = float(np.max(scores) - np.min(scores))
        imbalanced = score_gap >= self.imbalance_gap

        # 影响最大的螺栓：优先用注意力权重，否则用风险分
        if attention_weights and len(attention_weights) >= bolt_count:
            aw = np.asarray(attention_weights[:bolt_count], dtype=float)
            top_influence_idx = int(np.argmax(aw))
            influence_source = 'attention'
            influence_value = round(float(aw[top_influence_idx]), 4)
        else:
            top_influence_idx = int(np.argmax(scores))
            influence_source = 'risk_score'
            influence_value = round(float(scores[top_influence_idx]), 2)

        most_influential = per_bolt[top_influence_idx]

        evidence = {
            'bolt_count': bolt_count,
            'insufficient_data': False,
            'status_code': status_code,
            'status': STATUS_LABELS.get(status_code, '未知'),
            'confidence': round(float(confidence), 4),
            'risk_score': round(float(risk_score), 2),
            'group_mean': round(float(np.mean([p['mean'] for p in per_bolt])), 2),
            'top_risky_bolts': top_risky,
            'imbalance': {
                'score_gap': round(score_gap, 2),
                'threshold': self.imbalance_gap,
                'is_imbalanced': imbalanced,
                'max_bolt_risk': round(float(np.max(scores)), 2),
                'min_bolt_risk': round(float(np.min(scores)), 2),
            },
            'most_influential_bolt': {
                'bolt_id': most_influential['bolt_id'],
                'index': most_influential['index'],
                'bolt_risk': most_influential['bolt_risk'],
                'source': influence_source,
                'value': influence_value,
            },
            'per_bolt': per_bolt,
        }

        evidence['reasons'] = self._flange_reasons(evidence)
        return evidence

    def _flange_reasons(self, ev: Dict[str, Any]) -> List[str]:
        """根据法兰面证据推导判级依据"""
        reasons: List[str] = []
        reasons.append(f"参与分析螺栓{ev['bolt_count']}个，组内平均预紧力{ev['group_mean']}")

        if ev['top_risky_bolts']:
            names = "、".join(
                f"{b['bolt_id']}(风险{b['bolt_risk']})" for b in ev['top_risky_bolts'])
            reasons.append(f"风险最高的螺栓：{names}")

        imb = ev['imbalance']
        if imb['is_imbalanced']:
            reasons.append(
                f"组内螺栓风险差达{imb['score_gap']}（最高{imb['max_bolt_risk']}/"
                f"最低{imb['min_bolt_risk']}），存在明显不均衡，"
                f"个别螺栓拖高整体风险")
        else:
            reasons.append(
                f"组内螺栓风险较均衡（差{imb['score_gap']}），整体趋势一致")

        mi = ev['most_influential_bolt']
        src = "注意力权重" if mi['source'] == 'attention' else "风险贡献"
        reasons.append(
            f"对整体判断影响最大的是螺栓{mi['bolt_id']}（按{src}={mi['value']}）")

        if ev.get('confidence', 1.0) < 0.7:
            reasons.append(
                f"模型置信度仅{ev['confidence'] * 100:.1f}%，建议结合现场复核")
        return reasons

    # ==================== 文本摘要（动态） ====================

    def render_bolt_summary(self, ev: Dict[str, Any]) -> str:
        """根据螺栓证据生成动态文本摘要"""
        if ev.get('data_points', 0) == 0:
            return "无有效预紧力数据，无法生成诊断报告。"

        status = ev['status']
        head = f"螺栓当前判定为【{status}】。"

        if ev.get('insufficient_data'):
            head += f" 注意：仅有{ev['data_points']}条有效数据，结论可靠性有限。"

        ro = ev['recent_overview']
        body = (f" 近{ro['count']}条预紧力均值{ro['mean']}、标准差{ro['std']}，"
                f"区间[{ro['min']}, {ro['max']}]。")

        parts = "；".join(ev['reasons'])
        tail = f" 判级依据：{parts}。"
        return head + body + tail

    def render_flange_summary(self, ev: Dict[str, Any]) -> str:
        """根据法兰面证据生成动态文本摘要"""
        if ev.get('bolt_count', 0) == 0:
            return "无有效螺栓数据，无法生成法兰面诊断报告。"

        head = f"法兰面当前判定为【{ev['status']}】。"
        parts = "；".join(ev['reasons'])
        return head + " " + parts + "。"

    # ==================== 对外接口 ====================

    def diagnose_bolt(
        self,
        node_id: str,
        data: np.ndarray,
        status_code: int,
        confidence: float,
        risk_score: float,
        prediction_id: Optional[int] = None,
        save_to_db: bool = True
    ) -> Dict[str, Any]:
        """
        生成单螺栓诊断报告

        Returns:
            Dict: {node_type, node_id, status, status_code, evidence, summary_text}
        """
        evidence = self.build_bolt_evidence(data, status_code, confidence, risk_score)
        summary = self.render_bolt_summary(evidence)

        report = {
            'node_type': '螺栓',
            'node_id': node_id,
            'status': evidence['status'],
            'status_code': status_code,
            'evidence': evidence,
            'summary_text': summary,
            'generated_at': datetime.now().isoformat(),
        }

        if save_to_db:
            self._save_report('螺栓', node_id, prediction_id, report)
        return report

    def diagnose_flange(
        self,
        node_id: str,
        multi_bolt_data: List[np.ndarray],
        status_code: int,
        confidence: float,
        risk_score: float,
        bolt_ids: Optional[List[str]] = None,
        attention_weights: Optional[List[float]] = None,
        prediction_id: Optional[int] = None,
        save_to_db: bool = True
    ) -> Dict[str, Any]:
        """生成法兰面诊断报告"""
        evidence = self.build_flange_evidence(
            multi_bolt_data, status_code, confidence, risk_score,
            bolt_ids=bolt_ids, attention_weights=attention_weights
        )
        summary = self.render_flange_summary(evidence)

        report = {
            'node_type': '法兰面',
            'node_id': node_id,
            'status': evidence['status'],
            'status_code': status_code,
            'evidence': evidence,
            'summary_text': summary,
            'generated_at': datetime.now().isoformat(),
        }

        if save_to_db:
            self._save_report('法兰面', node_id, prediction_id, report)
        return report

    def _save_report(
        self,
        node_type: str,
        node_id: str,
        prediction_id: Optional[int],
        report: Dict[str, Any]
    ) -> None:
        """持久化诊断报告（数据库不可用时降级为静默跳过）"""
        try:
            from app.utils.database import get_db, DiagnosisReport
            with get_db() as db:
                if db is None:
                    return
                record = DiagnosisReport(
                    node_type=node_type,
                    node_id=str(node_id),
                    prediction_id=prediction_id,
                    status=report['status'],
                    status_code=report['status_code'],
                    summary_text=report['summary_text'],
                    evidence=json.dumps(report['evidence'], ensure_ascii=False),
                    create_time=datetime.now()
                )
                db.add(record)
                db.commit()
        except Exception as e:
            logger.warning(f"诊断报告持久化失败（已降级）: {e}")

    def get_reports(
        self,
        node_type: Optional[str] = None,
        node_id: Optional[str] = None,
        limit: int = 20
    ) -> List[Dict[str, Any]]:
        """查询历史诊断报告"""
        try:
            from app.utils.database import get_db, DiagnosisReport
            with get_db() as db:
                if db is None:
                    return []
                query = db.query(DiagnosisReport)
                if node_type:
                    query = query.filter(DiagnosisReport.node_type == node_type)
                if node_id:
                    query = query.filter(DiagnosisReport.node_id == str(node_id))
                rows = query.order_by(
                    DiagnosisReport.create_time.desc()).limit(limit).all()
                return [self._row_to_dict(r) for r in rows]
        except Exception as e:
            logger.warning(f"查询诊断报告失败（已降级）: {e}")
            return []

    @staticmethod
    def _row_to_dict(r) -> Dict[str, Any]:
        """将ORM记录转为字典"""
        try:
            evidence = json.loads(r.evidence) if r.evidence else {}
        except Exception:
            evidence = {}
        return {
            'id': r.id,
            'node_type': r.node_type,
            'node_id': r.node_id,
            'prediction_id': r.prediction_id,
            'status': r.status,
            'status_code': r.status_code,
            'summary_text': r.summary_text,
            'evidence': evidence,
            'create_time': r.create_time.isoformat() if r.create_time else None,
        }
