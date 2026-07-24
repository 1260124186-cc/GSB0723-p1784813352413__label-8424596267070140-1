"""
数据漂移监控模块

定期分析线上数据分布与训练基线的偏离程度，并监控预测输出是否“变味”。

主要功能:
1. 按螺栓/法兰面维度统计最近 1/7/30 天的数据特征
   （均值、标准差、分位数、异常点比例、波动率、缺失情况）
2. 与训练时登记的基线（model_registry.baseline_stats）比较
3. 输出分级：none/slight/moderate/severe（无/轻微/明显/严重变化）
4. 输出漂移：近一周高等级预警占比、平均置信度、风险评分分布变化
5. 达到明显程度时自动创建重训任务，供算法组接手

设计说明:
- compute_feature_stats / classify_drift 为纯函数，便于测试且不依赖DB。
- 数据读取与持久化在服务方法中完成，数据库不可用时自动降级。

使用示例:
    from app.services.drift_service import DriftService

    service = DriftService()
    result = service.analyze_node('螺栓', '1001')
"""

import json
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any

from loguru import logger

from app.utils.config import config


def _as_dt(value: Any) -> Optional[datetime]:
    """把可能是字符串/日期的取值统一转为 datetime（跨 MySQL/SQLite 兼容）"""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f",
                "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(str(value), fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(str(value))
    except Exception:
        return None


# 漂移分级顺序（用于阈值比较）
DRIFT_LEVELS = ['none', 'slight', 'moderate', 'severe']


def compute_feature_stats(data: np.ndarray, expected_count: Optional[int] = None) -> Dict[str, float]:
    """
    计算一段数据的特征统计（纯函数）

    Args:
        data: 预紧力数据（可能含 NaN）
        expected_count: 期望的数据点数量，用于估算缺失比例

    Returns:
        Dict: 特征统计字典
    """
    arr = np.asarray(data, dtype=float)
    total = len(arr)
    valid = arr[~np.isnan(arr)]
    n = len(valid)

    if expected_count and expected_count > 0:
        missing_ratio = max(0.0, 1.0 - total / expected_count) if total < expected_count \
            else float(total - n) / total if total > 0 else 0.0
    else:
        missing_ratio = float(total - n) / total if total > 0 else 0.0

    if n == 0:
        return {
            'count': 0, 'mean': 0.0, 'std': 0.0,
            'p25': 0.0, 'p50': 0.0, 'p75': 0.0,
            'volatility': 0.0, 'anomaly_ratio': 0.0,
            'missing_ratio': round(missing_ratio, 4),
        }

    mean = float(np.mean(valid))
    std = float(np.std(valid))
    volatility = std / abs(mean) if abs(mean) > 1e-6 else std

    # 异常点比例（z-score > 3）
    if n >= 3 and std > 1e-9:
        z = np.abs((valid - mean) / std)
        anomaly_ratio = float(np.sum(z > 3.0)) / n
    else:
        anomaly_ratio = 0.0

    return {
        'count': n,
        'mean': round(mean, 4),
        'std': round(std, 4),
        'p25': round(float(np.percentile(valid, 25)), 4),
        'p50': round(float(np.percentile(valid, 50)), 4),
        'p75': round(float(np.percentile(valid, 75)), 4),
        'volatility': round(volatility, 4),
        'anomaly_ratio': round(anomaly_ratio, 4),
        'missing_ratio': round(missing_ratio, 4),
    }


def classify_drift(
    current: Dict[str, float],
    baseline: Dict[str, float],
    ref_change: Dict[str, float],
    weights: Dict[str, float],
    level_thresholds: Dict[str, float]
) -> Dict[str, Any]:
    """
    比较当前特征与基线，计算综合漂移评分并分级（纯函数）

    Args:
        current: 当前窗口特征
        baseline: 训练基线特征
        ref_change: 各特征达到满分漂移的参考变化量
        weights: 各特征权重
        level_thresholds: 分级阈值 {slight, moderate, severe}

    Returns:
        Dict: {drift_score, drift_level, detail}
    """
    detail: Dict[str, Any] = {}
    total_score = 0.0
    total_weight = 0.0

    # 相对变化类特征
    relative_features = ['mean', 'std', 'p50', 'volatility']
    # 绝对变化类特征（本身是比例）
    absolute_features = ['anomaly_ratio', 'missing_ratio']

    for feat in relative_features:
        if feat not in weights:
            continue
        base_val = baseline.get(feat)
        cur_val = current.get(feat)
        if base_val is None or cur_val is None:
            continue
        denom = abs(base_val) if abs(base_val) > 1e-6 else 1.0
        rel_change = abs(cur_val - base_val) / denom
        ref = ref_change.get(feat, 0.2) or 0.2
        feat_score = min(1.0, rel_change / ref)
        w = weights[feat]
        total_score += feat_score * w
        total_weight += w
        detail[feat] = {
            'baseline': base_val,
            'current': cur_val,
            'relative_change': round(rel_change, 4),
            'feature_score': round(feat_score, 4),
        }

    for feat in absolute_features:
        if feat not in weights:
            continue
        base_val = baseline.get(feat, 0.0)
        cur_val = current.get(feat, 0.0)
        abs_change = abs(cur_val - base_val)
        ref = ref_change.get(feat, 0.1) or 0.1
        feat_score = min(1.0, abs_change / ref)
        w = weights[feat]
        total_score += feat_score * w
        total_weight += w
        detail[feat] = {
            'baseline': base_val,
            'current': cur_val,
            'absolute_change': round(abs_change, 4),
            'feature_score': round(feat_score, 4),
        }

    drift_score = round(total_score / total_weight, 4) if total_weight > 0 else 0.0

    slight = level_thresholds.get('slight', 0.15)
    moderate = level_thresholds.get('moderate', 0.30)
    severe = level_thresholds.get('severe', 0.50)

    if drift_score < slight:
        level = 'none'
    elif drift_score < moderate:
        level = 'slight'
    elif drift_score < severe:
        level = 'moderate'
    else:
        level = 'severe'

    return {
        'drift_score': drift_score,
        'drift_level': level,
        'detail': detail,
    }


def level_ge(level: str, threshold: str) -> bool:
    """判断漂移分级是否达到（>=）某阈值等级"""
    try:
        return DRIFT_LEVELS.index(level) >= DRIFT_LEVELS.index(threshold)
    except ValueError:
        return False


# ==================== 输出分布监控（纯函数） ====================

def compute_output_distribution(
    records: List[Dict[str, Any]],
    risk_quantiles: List[float],
    confidence_bins: List[float],
    high_level_pw_types: Optional[set] = None,
) -> Dict[str, Any]:
    """
    从一批预测输出记录计算分布画像（纯函数）。

    Args:
        records: 每条含 {pw_type, confidence, risk_score, conclusion(可选)}
        risk_quantiles: 风险评分分位点，如 [0.1, 0.5, 0.9]
        confidence_bins: 置信度分层边界，如 [0,0.6,0.8,1.0] => 低/中/高 三层
        high_level_pw_types: 视为高等级的 pw_type 集合

    Returns:
        Dict: 含样本数、高等级占比、风险分位数、置信度分层占比、误报率/漏报率
    """
    high_level_pw_types = high_level_pw_types or {'检查级预警', '紧急级预警', '故障'}
    total = len(records)
    if total == 0:
        return {
            'total': 0, 'high_level_ratio': 0.0,
            'risk_quantiles': {}, 'confidence_strata': {},
            'false_positive_rate': None, 'false_negative_rate': None,
            'avg_confidence': None,
        }

    risks = np.array([r['risk_score'] for r in records if r.get('risk_score') is not None],
                     dtype=float)
    confs = np.array([r['confidence'] for r in records if r.get('confidence') is not None],
                     dtype=float)
    high_count = sum(1 for r in records if r.get('pw_type') in high_level_pw_types)

    # 风险评分分位数
    rq = {}
    if risks.size:
        for q in risk_quantiles:
            rq[str(q)] = round(float(np.quantile(risks, q)), 3)

    # 置信度分层占比
    strata = {}
    labels = ['low', 'mid', 'high']
    if confs.size:
        # 用 bins 分层：低[b0,b1) 中[b1,b2) 高[b2,b3]
        for i in range(len(confidence_bins) - 1):
            lo, hi = confidence_bins[i], confidence_bins[i + 1]
            name = labels[i] if i < len(labels) else f'bin{i}'
            if i == len(confidence_bins) - 2:
                cnt = int(np.sum((confs >= lo) & (confs <= hi)))
            else:
                cnt = int(np.sum((confs >= lo) & (confs < hi)))
            strata[name] = round(cnt / confs.size, 4)

    # 误报率/漏报率（基于已回流的复核/回溯结论）
    fp = sum(1 for r in records if r.get('conclusion') == 'false_positive')
    tp = sum(1 for r in records if r.get('conclusion') == 'true_positive')
    fn = sum(1 for r in records if r.get('conclusion') in ('false_negative', 'escalated'))
    labeled_alarm = fp + tp
    labeled_total = fp + tp + fn
    fpr = round(fp / labeled_alarm, 4) if labeled_alarm else None
    fnr = round(fn / labeled_total, 4) if labeled_total else None

    return {
        'total': total,
        'high_level_ratio': round(high_count / total, 4),
        'risk_quantiles': rq,
        'confidence_strata': strata,
        'false_positive_rate': fpr,
        'false_negative_rate': fnr,
        'avg_confidence': round(float(np.mean(confs)), 4) if confs.size else None,
    }


def _js_divergence(p: Dict[str, float], q: Dict[str, float]) -> float:
    """两个离散分布（同键）的 Jensen-Shannon 散度近似（纯函数）"""
    keys = set(p) | set(q)
    if not keys:
        return 0.0
    pv = np.array([p.get(k, 0.0) for k in keys], dtype=float)
    qv = np.array([q.get(k, 0.0) for k in keys], dtype=float)
    ps = pv.sum() or 1.0
    qs = qv.sum() or 1.0
    pv, qv = pv / ps, qv / qs
    m = 0.5 * (pv + qv)

    def _kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.where(b[mask] > 0, b[mask], 1e-12))))

    return round(0.5 * _kl(pv, m) + 0.5 * _kl(qv, m), 4)


def compare_distributions(
    current: Dict[str, Any],
    baseline: Dict[str, Any],
    thresholds: Dict[str, float],
) -> Dict[str, Any]:
    """
    对比“当前分布 vs 历史基准分布”，输出明显变化的证据（纯函数）。

    比较维度：风险分位数偏移、置信度分层分布距离、高等级占比变化、
    误报率变化、漏报率变化。

    Returns:
        Dict: {changed, signals, metrics}
    """
    signals = []
    metrics = {}

    # 风险分位数偏移（取最大偏移）
    max_qshift = 0.0
    q_detail = {}
    for k, cur_v in (current.get('risk_quantiles') or {}).items():
        base_v = (baseline.get('risk_quantiles') or {}).get(k)
        if base_v is not None:
            shift = abs(cur_v - base_v)
            q_detail[k] = {'baseline': base_v, 'current': cur_v, 'shift': round(shift, 3)}
            max_qshift = max(max_qshift, shift)
    metrics['risk_quantile_shift'] = round(max_qshift, 3)
    metrics['risk_quantile_detail'] = q_detail
    if max_qshift >= thresholds.get('risk_quantile_shift', 1.5):
        signals.append(f"风险评分分位数最大偏移{max_qshift:.2f}，分布明显移动")

    # 置信度分层分布距离
    js = _js_divergence(
        current.get('confidence_strata') or {},
        baseline.get('confidence_strata') or {},
    )
    metrics['confidence_distribution_distance'] = js
    if js >= thresholds.get('distribution_distance', 0.25):
        signals.append(f"置信度分层分布距离{js}，与历史差异明显")

    # 高等级占比变化
    hl_delta = round((current.get('high_level_ratio') or 0) -
                     (baseline.get('high_level_ratio') or 0), 4)
    metrics['high_level_ratio_delta'] = hl_delta
    if hl_delta >= thresholds.get('high_level_ratio_delta', 0.15):
        signals.append(f"高等级预警占比较历史上升{hl_delta * 100:.1f}%")

    # 误报率变化
    fpr_delta = _safe_delta(current.get('false_positive_rate'),
                            baseline.get('false_positive_rate'))
    metrics['false_positive_rate_delta'] = fpr_delta
    if fpr_delta is not None and fpr_delta >= thresholds.get('false_positive_rate_delta', 0.15):
        signals.append(f"误报率较历史上升{fpr_delta * 100:.1f}%")

    # 漏报率变化
    fnr_delta = _safe_delta(current.get('false_negative_rate'),
                            baseline.get('false_negative_rate'))
    metrics['false_negative_rate_delta'] = fnr_delta
    if fnr_delta is not None and fnr_delta >= thresholds.get('false_negative_rate_delta', 0.10):
        signals.append(f"漏报率较历史上升{fnr_delta * 100:.1f}%")

    return {
        'changed': len(signals) > 0,
        'signals': signals,
        'metrics': metrics,
    }


def _safe_delta(cur: Optional[float], base: Optional[float]) -> Optional[float]:
    """两个可能为 None 的比率之差"""
    if cur is None or base is None:
        return None
    return round(cur - base, 4)


def decide_action(
    input_drift_level: str,
    output_compare: Dict[str, Any],
    fp_rate_delta: Optional[float],
    fn_rate_delta: Optional[float],
    metric_regression: Optional[float],
    policy: Dict[str, Any],
) -> Dict[str, Any]:
    """
    决策引擎（纯函数）：区分该重训 / 回退版本 / 只调阈值策略。

    规则（按优先级）：
    1. 当前版本关键指标较历史最优明显回退 -> rollback（回退版本）
    2. 输入数据分布达到重训级，或漏报率上升为主 -> retrain（重训）
    3. 仅输出分布明显变化(输入未漂移)，或误报率上升为主 -> adjust_threshold（调阈值）
    4. 否则 none

    Returns:
        Dict: {recommended_action, confidence, reasons}
    """
    reasons = []
    retrain_level = policy.get('retrain_input_level', 'moderate')
    metric_gap = policy.get('metric_regression_gap', 0.05)
    fp_gap = policy.get('fp_dominant_gap', 0.10)
    fn_gap = policy.get('fn_dominant_gap', 0.05)

    input_drifted = level_ge(input_drift_level, retrain_level)
    output_changed = output_compare.get('changed', False)

    # 1) 版本指标回退 -> 回退
    if metric_regression is not None and metric_regression >= metric_gap:
        reasons.append(
            f"当前生效版本关键指标较历史最优下降{metric_regression:.3f}"
            f"(>={metric_gap})，疑为新版本上线后变差")
        return {'recommended_action': 'rollback', 'confidence': 'high',
                'reasons': reasons}

    # 2) 漏报为主 或 输入分布漂移 -> 重训
    fn_dominant = (fn_rate_delta is not None and fn_rate_delta >= fn_gap and
                   (fp_rate_delta is None or fn_rate_delta >= fp_rate_delta))
    if input_drifted:
        reasons.append(f"输入数据分布漂移达到{input_drift_level}级，数据已变，建议重训")
    if fn_dominant:
        reasons.append(f"漏报率上升为主(+{fn_rate_delta * 100:.1f}%)，模型漏掉真实风险，建议重训")
    if input_drifted or fn_dominant:
        return {'recommended_action': 'retrain', 'confidence': 'high',
                'reasons': reasons}

    # 3) 误报为主 或 仅输出分布变化 -> 调阈值
    fp_dominant = (fp_rate_delta is not None and fp_rate_delta >= fp_gap and
                   (fn_rate_delta is None or fp_rate_delta > fn_rate_delta))
    if fp_dominant:
        reasons.append(f"误报率上升为主(+{fp_rate_delta * 100:.1f}%)但漏报未升，"
                       f"数据未明显漂移，建议先调整阈值策略")
        return {'recommended_action': 'adjust_threshold', 'confidence': 'medium',
                'reasons': reasons}
    if output_changed and not input_drifted:
        reasons.append("输出分布明显变化但输入数据分布未明显漂移，"
                       "优先调整预警阈值/策略而非重训")
        return {'recommended_action': 'adjust_threshold', 'confidence': 'medium',
                'reasons': reasons}

    reasons.append("输入输出均未见明显异常，维持现状")
    return {'recommended_action': 'none', 'confidence': 'low', 'reasons': reasons}


class DriftService:
    """
    数据漂移监控服务类

    Attributes:
        cfg: drift_monitoring 配置
        windows: 分析窗口（天）
    """

    def __init__(self):
        self.cfg = config.get('drift_monitoring', {}) or {}
        self.windows = self.cfg.get('windows', [1, 7, 30])
        self.level_thresholds = self.cfg.get('level_thresholds', {
            'slight': 0.15, 'moderate': 0.30, 'severe': 0.50
        })
        self.ref_change = self.cfg.get('feature_ref_change', {})
        self.weights = self.cfg.get('feature_weights', {
            'mean': 0.30, 'std': 0.20, 'p50': 0.10,
            'volatility': 0.20, 'anomaly_ratio': 0.15, 'missing_ratio': 0.05
        })
        self.output_cfg = self.cfg.get('output_drift', {})
        self.retrain_trigger_level = self.cfg.get('retrain_trigger_level', 'moderate')
        self.decision_cfg = self.cfg.get('decision', {})
        # 输出分布监控参数
        self.risk_quantiles = self.output_cfg.get('risk_quantiles', [0.1, 0.5, 0.9])
        self.confidence_bins = self.output_cfg.get('confidence_bins', [0.0, 0.6, 0.8, 1.0])
        self.dist_thresholds = self.output_cfg.get('thresholds', {})
        self.segment_by = self.output_cfg.get('segment_by', ['node'])
        self.shifts_cfg = self.output_cfg.get('shifts', {})
        self.seasons_cfg = self.output_cfg.get('seasons', {})
        self.cur_window_days = self.output_cfg.get('current_window_days', 7)
        self.base_window_days = self.output_cfg.get('baseline_window_days', 30)
        logger.info("数据漂移监控服务初始化完成")

    # ==================== 数据读取 ====================

    def _get_window_data(
        self,
        node_type: str,
        node_id: str,
        days: int
    ) -> np.ndarray:
        """读取节点在最近 days 天内的预紧力数据"""
        try:
            from app.utils.database import get_db
            from sqlalchemy import text
            cutoff = datetime.now() - timedelta(days=days)
            with get_db() as db:
                if db is None:
                    return np.array([])
                if node_type in ('螺栓', 'bolt'):
                    query = text("""
                        SELECT ptf FROM sc_bolt_data
                        WHERE sensor_id = :sid
                            AND create_time >= :cutoff
                        ORDER BY create_time ASC
                    """)
                    rows = db.execute(query, {'sid': node_id, 'cutoff': cutoff}).fetchall()
                else:
                    query = text("""
                        SELECT ptf FROM sc_bolt_data
                        WHERE CONCAT(collector_id, '-', splitter_num, '-', position) = :fid
                            AND create_time >= :cutoff
                        ORDER BY create_time ASC
                    """)
                    rows = db.execute(query, {'fid': node_id, 'cutoff': cutoff}).fetchall()
                return np.array([r[0] for r in rows if r[0] is not None], dtype=float)
        except Exception as e:
            logger.warning(f"读取漂移窗口数据失败（已降级）: {e}")
            return np.array([])

    def _get_baseline(self, node_type: str, node_id: str) -> Optional[Dict[str, float]]:
        """从模型注册中心获取生效版本的训练基线统计"""
        try:
            from app.services.model_registry_service import ModelRegistryService
            registry = ModelRegistryService()
            model_type = 'bolt' if node_type in ('螺栓', 'bolt') else 'flange'
            active = registry.get_active_version(model_type, node_id)
            if active and active.get('baseline_stats'):
                bs = active['baseline_stats']
                return bs if isinstance(bs, dict) else json.loads(bs)
        except Exception as e:
            logger.warning(f"读取训练基线失败（已降级）: {e}")
        return None

    # ==================== 输出漂移 ====================

    def analyze_output_drift(self, node_type: str, node_id: str) -> Dict[str, Any]:
        """
        分析近一周预测输出是否变味：高等级预警占比、平均置信度、风险分分布
        """
        result = {
            'available': False,
            'high_level_ratio': 0.0,
            'avg_confidence': None,
            'avg_risk_score': None,
            'total': 0,
            'suspicious': False,
            'reasons': [],
        }
        try:
            from app.utils.database import get_db, AbnormalPrediction
            with get_db() as db:
                if db is None:
                    return result
                from sqlalchemy import text
                if node_type in ('螺栓', 'bolt'):
                    cond = "node_type='螺栓' AND bolt_id = :nid"
                    params = {'nid': node_id, 'cutoff': datetime.now() - timedelta(days=7)}
                else:
                    cond = "node_type='法兰面' AND flm_id = :nid"
                    params = {'nid': node_id, 'cutoff': datetime.now() - timedelta(days=7)}
                query = text(f"""
                    SELECT pw_type, confidence, risk_score FROM sci_abnormal_prediction
                    WHERE {cond}
                        AND create_time >= :cutoff
                """)
                rows = db.execute(query, params).fetchall()
        except Exception as e:
            logger.warning(f"读取输出漂移数据失败（已降级）: {e}")
            return result

        if not rows:
            return result

        total = len(rows)
        high_levels = {'检查级预警', '紧急级预警', '故障'}
        high_count = sum(1 for r in rows if r[0] in high_levels)
        confidences = [r[1] for r in rows if r[1] is not None]
        risks = [r[2] for r in rows if r[2] is not None]

        high_ratio = high_count / total
        avg_conf = float(np.mean(confidences)) if confidences else None
        avg_risk = float(np.mean(risks)) if risks else None

        reasons = []
        high_thresh = self.output_cfg.get('high_level_ratio_threshold', 0.30)
        low_conf = self.output_cfg.get('low_confidence_threshold', 0.6)
        suspicious = False
        if high_ratio >= high_thresh:
            suspicious = True
            reasons.append(f"近一周高等级预警占比{high_ratio * 100:.1f}%超过阈值{high_thresh * 100:.0f}%")
        if avg_conf is not None and avg_conf < low_conf:
            suspicious = True
            reasons.append(f"近一周平均置信度{avg_conf:.2f}偏低")

        result.update({
            'available': True,
            'high_level_ratio': round(high_ratio, 4),
            'avg_confidence': round(avg_conf, 4) if avg_conf is not None else None,
            'avg_risk_score': round(avg_risk, 4) if avg_risk is not None else None,
            'total': total,
            'suspicious': suspicious,
            'reasons': reasons,
        })
        return result

    # ==================== 分段分布输出漂移 ====================

    def _shift_of(self, dt: datetime) -> str:
        """根据小时判定班次（支持跨零点的夜班）"""
        if not isinstance(dt, datetime):
            return '未知'
        h = dt.hour
        for name, rng in self.shifts_cfg.items():
            lo, hi = rng[0], rng[1]
            if lo < hi:
                if lo <= h < hi:
                    return name
            else:  # 跨零点
                if h >= lo or h < hi:
                    return name
        return '未知'

    def _season_of(self, dt: datetime) -> str:
        """根据月份判定季节"""
        if not isinstance(dt, datetime):
            return '未知'
        m = dt.month
        for name, months in self.seasons_cfg.items():
            if m in months:
                return name
        return '未知'

    def _line_of(self, node_type: str, node_id: str) -> str:
        """
        产线归属：法兰面ID形如 collector-splitter-position，取 collector 作为产线；
        螺栓则回查其所属采集器作为产线，查不到时归为 node_id 自身。
        """
        if node_type in ('法兰面', 'flange'):
            return str(node_id).split('-')[0]
        try:
            from app.utils.database import get_db
            from sqlalchemy import text
            with get_db() as db:
                if db is None:
                    return 'unknown'
                row = db.execute(text("""
                    SELECT collector_id FROM sc_bolt_data WHERE sensor_id = :nid LIMIT 1
                """), {'nid': node_id}).fetchone()
                return str(row[0]) if row and row[0] is not None else 'unknown'
        except Exception:
            return 'unknown'

    def _load_prediction_records(
        self, node_type: str, node_id: str, days: int
    ) -> List[Dict[str, Any]]:
        """
        读取节点最近 days 天的预测输出记录，并联结复核/回溯结论。
        每条含 pw_type/confidence/risk_score/create_time/conclusion。
        """
        try:
            from app.utils.database import get_db
            from sqlalchemy import text
            cutoff = datetime.now() - timedelta(days=days)
            with get_db() as db:
                if db is None:
                    return []
                if node_type in ('螺栓', 'bolt'):
                    cond = "p.node_type='螺栓' AND p.bolt_id = :nid"
                else:
                    cond = "p.node_type='法兰面' AND p.flm_id = :nid"
                # 左联结复核任务，带回结论（真异常/误报/升级）
                rows = db.execute(text(f"""
                    SELECT p.pw_type, p.confidence, p.risk_score, p.create_time,
                           r.conclusion
                    FROM sci_abnormal_prediction p
                    LEFT JOIN sci_review_task r ON r.prediction_id = p.id
                    WHERE {cond}
                        AND p.create_time >= :cutoff
                    ORDER BY p.create_time ASC
                """), {'nid': str(node_id), 'cutoff': cutoff}).fetchall()
                return [{
                    'pw_type': r[0], 'confidence': r[1], 'risk_score': r[2],
                    'create_time': _as_dt(r[3]), 'conclusion': r[4],
                } for r in rows]
        except Exception as e:
            logger.warning(f"读取预测输出记录失败（已降级）: {e}")
            return []

    def _segment_records(
        self, node_type: str, node_id: str, records: List[Dict[str, Any]]
    ) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
        """
        按配置维度对记录分段。返回 {dimension: {segment_value: [records]}}。
        """
        line = self._line_of(node_type, node_id) if 'line' in self.segment_by else None
        seg: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for dim in self.segment_by:
            seg[dim] = {}
        for rec in records:
            dt = rec.get('create_time')
            for dim in self.segment_by:
                if dim == 'node':
                    key = str(node_id)
                elif dim == 'line':
                    key = line or 'unknown'
                elif dim == 'shift':
                    key = self._shift_of(dt)
                elif dim == 'season':
                    key = self._season_of(dt)
                else:
                    key = 'all'
                seg[dim].setdefault(key, []).append(rec)
        return seg

    def analyze_output_drift_segmented(
        self, node_type: str, node_id: str
    ) -> Dict[str, Any]:
        """
        分段分布输出漂移：当前窗口 vs 历史基准窗口，按 node/line/shift/season 分段，
        比较风险分位数、置信度分层、高等级占比、误报率/漏报率的变化。
        """
        cur_records = self._load_prediction_records(node_type, node_id, self.cur_window_days)
        base_records = self._load_prediction_records(node_type, node_id, self.base_window_days)

        result = {
            'available': len(cur_records) > 0 and len(base_records) > 0,
            'current_total': len(cur_records),
            'baseline_total': len(base_records),
            'overall': None,
            'segments': {},
            'changed': False,
            'signals': [],
            # 兼容旧字段
            'high_level_ratio': 0.0,
            'avg_confidence': None,
            'avg_risk_score': None,
            'suspicious': False,
            'reasons': [],
        }
        if not result['available']:
            return result

        # 整体对比
        cur_dist = compute_output_distribution(
            cur_records, self.risk_quantiles, self.confidence_bins)
        base_dist = compute_output_distribution(
            base_records, self.risk_quantiles, self.confidence_bins)
        overall_cmp = compare_distributions(cur_dist, base_dist, self.dist_thresholds)
        result['overall'] = {
            'current': cur_dist, 'baseline': base_dist,
            'compare': overall_cmp,
        }
        signals = list(overall_cmp['signals'])

        # 分段对比
        cur_seg = self._segment_records(node_type, node_id, cur_records)
        base_seg = self._segment_records(node_type, node_id, base_records)
        for dim in self.segment_by:
            result['segments'][dim] = {}
            for seg_key, cur_recs in cur_seg.get(dim, {}).items():
                base_recs = base_seg.get(dim, {}).get(seg_key, [])
                if len(cur_recs) < 3 or len(base_recs) < 3:
                    continue  # 样本太少不做分段判定
                c = compute_output_distribution(
                    cur_recs, self.risk_quantiles, self.confidence_bins)
                b = compute_output_distribution(
                    base_recs, self.risk_quantiles, self.confidence_bins)
                cmp = compare_distributions(c, b, self.dist_thresholds)
                result['segments'][dim][seg_key] = {
                    'current': c, 'baseline': b, 'compare': cmp,
                }
                if cmp['changed']:
                    for s in cmp['signals']:
                        signals.append(f"[{dim}={seg_key}] {s}")

        result['changed'] = len(signals) > 0
        result['signals'] = signals
        # 兼容旧字段
        result['high_level_ratio'] = cur_dist['high_level_ratio']
        result['avg_confidence'] = cur_dist['avg_confidence']
        result['avg_risk_score'] = cur_dist['risk_quantiles'].get(
            str(self.risk_quantiles[len(self.risk_quantiles) // 2])) \
            if cur_dist['risk_quantiles'] else None
        result['suspicious'] = result['changed']
        result['reasons'] = signals
        # 暴露整体 FP/FN 变化，供决策引擎使用
        result['fp_rate_delta'] = overall_cmp['metrics'].get('false_positive_rate_delta')
        result['fn_rate_delta'] = overall_cmp['metrics'].get('false_negative_rate_delta')
        return result

    # ==================== 主分析流程 ====================

    def analyze_node(
        self,
        node_type: str,
        node_id: str,
        save_to_db: bool = True,
        auto_retrain: bool = True
    ) -> Dict[str, Any]:
        """
        分析单个节点的漂移情况（多窗口 + 输出漂移）

        Returns:
            Dict: 含各窗口漂移分级、综合最严重分级、是否触发重训
        """
        baseline = self._get_baseline(node_type, node_id)
        windows_result = {}
        worst_level = 'none'
        worst_score = 0.0

        for days in self.windows:
            data = self._get_window_data(node_type, node_id, days)
            stats = compute_feature_stats(data)
            if baseline is None or stats['count'] == 0:
                windows_result[f'{days}d'] = {
                    'feature_stats': stats,
                    'drift_score': None,
                    'drift_level': 'unknown',
                    'detail': {},
                    'note': '无基线或无数据，无法比较' if baseline is None else '窗口无数据',
                }
                continue
            cls = classify_drift(
                stats, baseline, self.ref_change, self.weights, self.level_thresholds)
            windows_result[f'{days}d'] = {
                'feature_stats': stats,
                'drift_score': cls['drift_score'],
                'drift_level': cls['drift_level'],
                'detail': cls['detail'],
            }
            if level_ge(cls['drift_level'], worst_level) and cls['drift_score'] >= worst_score:
                worst_level = cls['drift_level']
                worst_score = cls['drift_score']

        # 输出漂移：分段分布对比（含风险分位数、置信度分层、FP/FN 变化）
        output_drift = self.analyze_output_drift_segmented(node_type, node_id)
        # 无历史可比时回退到旧版快速阈值判断，保证不空转
        if not output_drift.get('available'):
            output_drift = self.analyze_output_drift(node_type, node_id)

        # 版本指标回退检测（当前生效版本 vs 历史最优版本）
        metric_regression = self._detect_metric_regression(node_type, node_id)

        # 决策引擎：区分该重训 / 回退版本 / 只调阈值
        decision = decide_action(
            input_drift_level=worst_level,
            output_compare={'changed': output_drift.get('changed',
                                                        output_drift.get('suspicious', False)),
                            'signals': output_drift.get('signals',
                                                        output_drift.get('reasons', []))},
            fp_rate_delta=output_drift.get('fp_rate_delta'),
            fn_rate_delta=output_drift.get('fn_rate_delta'),
            metric_regression=metric_regression,
            policy=self.decision_cfg,
        )

        need_retrain = level_ge(worst_level, self.retrain_trigger_level) or \
            output_drift.get('suspicious', False) or output_drift.get('changed', False)

        result = {
            'node_type': node_type,
            'node_id': node_id,
            'baseline_available': baseline is not None,
            'windows': windows_result,
            'output_drift': output_drift,
            'overall_drift_level': worst_level,
            'overall_drift_score': round(worst_score, 4),
            'metric_regression': metric_regression,
            'decision': decision,
            'need_retrain': need_retrain,
            'analyzed_at': datetime.now().isoformat(),
        }

        if save_to_db:
            report_id = self._save_report(node_type, node_id, baseline, result)
            result['report_id'] = report_id
            if need_retrain and auto_retrain:
                self._create_retrain_task(node_type, node_id, result, report_id)

        return result

    def _save_report(
        self,
        node_type: str,
        node_id: str,
        baseline: Optional[Dict[str, float]],
        result: Dict[str, Any]
    ) -> Optional[int]:
        """持久化漂移报告，返回报告ID"""
        try:
            from app.utils.database import get_db, DriftReport
            with get_db() as db:
                if db is None:
                    return None
                # 取最长窗口的特征统计作为主记录
                main_window = f"{max(self.windows)}d"
                feature_stats = result['windows'].get(main_window, {}).get('feature_stats', {})
                record = DriftReport(
                    node_type=node_type,
                    node_id=str(node_id),
                    window=main_window,
                    drift_level=result['overall_drift_level'],
                    drift_score=result['overall_drift_score'],
                    feature_stats=json.dumps(feature_stats, ensure_ascii=False),
                    baseline_stats=json.dumps(baseline, ensure_ascii=False) if baseline else None,
                    output_drift=json.dumps(result['output_drift'], ensure_ascii=False),
                    detail=json.dumps(result['windows'], ensure_ascii=False),
                    need_retrain=1 if result['need_retrain'] else 0,
                    create_time=datetime.now()
                )
                db.add(record)
                db.flush()
                report_id = record.id
                db.commit()
                return report_id
        except Exception as e:
            logger.warning(f"漂移报告持久化失败（已降级）: {e}")
            return None

    def _detect_metric_regression(self, node_type: str, node_id: str) -> Optional[float]:
        """
        检测当前生效版本关键指标相对历史最优版本的下降幅度。

        Returns:
            float: 下降幅度(>0 表示变差)，无法比较时返回 None
        """
        try:
            from app.services.model_registry_service import ModelRegistryService
            reg = ModelRegistryService()
            model_type = 'bolt' if node_type in ('螺栓', 'bolt') else 'flange'
            versions = reg.get_all_versions(model_type, node_id)
            if len(versions) < 2:
                return None
            key = self.decision_cfg.get('key_metric', 'val_acc')
            active = None
            best = None
            for v in versions:
                metric = (v.get('metrics') or {}).get(key)
                if metric is None:
                    continue
                if v.get('status') == 'active':
                    active = metric
                if best is None or metric > best:
                    best = metric
            if active is None or best is None:
                return None
            return round(float(best - active), 4)
        except Exception as e:
            logger.warning(f"检测版本指标回退失败（已降级）: {e}")
            return None

    def _create_retrain_task(
        self,
        node_type: str,
        node_id: str,
        result: Dict[str, Any],
        report_id: Optional[int]
    ) -> None:
        """漂移达到阈值时创建重训任务，沉淀分段证据+FP/FN趋势+推荐动作"""
        try:
            from app.services.review_service import ReviewService
            model_type = 'bolt' if node_type in ('螺栓', 'bolt') else 'flange'
            decision = result.get('decision', {})
            action = decision.get('recommended_action', 'retrain')
            od = result.get('output_drift', {})
            # 优先级：severe漂移 或 建议回退/重训 -> high
            if result['overall_drift_level'] == 'severe' or action in ('rollback', 'retrain'):
                priority = 'high'
            else:
                priority = 'medium'
            ReviewService().create_retrain_task(
                model_type=model_type,
                node_type=node_type,
                node_id=node_id,
                reason='drift',
                source_ref=str(report_id) if report_id else None,
                priority=priority,
                detail={
                    'overall_drift_level': result['overall_drift_level'],
                    'overall_drift_score': result['overall_drift_score'],
                    'metric_regression': result.get('metric_regression'),
                    # 决策与证据，帮助算法组区分：重训/回退/调阈值
                    'recommended_action': action,
                    'decision': decision,
                    'output_drift_signals': od.get('signals', od.get('reasons', [])),
                    'output_drift_segments': od.get('segments', {}),
                    'fp_rate_delta': od.get('fp_rate_delta'),
                    'fn_rate_delta': od.get('fn_rate_delta'),
                }
            )
            logger.info(
                f"漂移触发重训任务: {node_type} {node_id} -> 漂移{result['overall_drift_level']}, "
                f"建议动作={action}")
        except Exception as e:
            logger.warning(f"创建漂移重训任务失败（已降级）: {e}")

    def analyze_all(self, node_type: str = 'bolt') -> Dict[str, Any]:
        """批量分析所有节点（供调度器调用）"""
        try:
            from app.services.training_service import TrainingService
            ts = TrainingService()
            if node_type == 'bolt':
                node_ids = ts._get_all_bolt_ids()
                nt = '螺栓'
            else:
                node_ids = ts._get_all_flange_ids()
                nt = '法兰面'
        except Exception as e:
            logger.warning(f"获取节点列表失败（已降级）: {e}")
            return {'total': 0, 'analyzed': 0, 'need_retrain': 0}

        analyzed = 0
        need_retrain = 0
        for nid in node_ids:
            try:
                r = self.analyze_node(nt, str(nid))
                analyzed += 1
                if r.get('need_retrain'):
                    need_retrain += 1
            except Exception as e:
                logger.error(f"节点 {nid} 漂移分析失败: {e}")
        return {'total': len(node_ids), 'analyzed': analyzed, 'need_retrain': need_retrain}

    def get_reports(
        self,
        node_type: Optional[str] = None,
        node_id: Optional[str] = None,
        limit: int = 20
    ) -> List[Dict[str, Any]]:
        """查询历史漂移报告"""
        try:
            from app.utils.database import get_db, DriftReport
            with get_db() as db:
                if db is None:
                    return []
                query = db.query(DriftReport)
                if node_type:
                    query = query.filter(DriftReport.node_type == node_type)
                if node_id:
                    query = query.filter(DriftReport.node_id == str(node_id))
                rows = query.order_by(
                    DriftReport.create_time.desc()).limit(limit).all()
                return [self._row_to_dict(r) for r in rows]
        except Exception as e:
            logger.warning(f"查询漂移报告失败（已降级）: {e}")
            return []

    @staticmethod
    def _row_to_dict(r) -> Dict[str, Any]:
        def _load(s):
            try:
                return json.loads(s) if s else None
            except Exception:
                return None
        return {
            'id': r.id,
            'node_type': r.node_type,
            'node_id': r.node_id,
            'window': r.window,
            'drift_level': r.drift_level,
            'drift_score': r.drift_score,
            'feature_stats': _load(r.feature_stats),
            'baseline_stats': _load(r.baseline_stats),
            'output_drift': _load(r.output_drift),
            'need_retrain': bool(r.need_retrain),
            'create_time': r.create_time.isoformat() if r.create_time else None,
        }
