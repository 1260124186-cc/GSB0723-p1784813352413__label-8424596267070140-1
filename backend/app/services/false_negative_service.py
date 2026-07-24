"""
漏报回溯机制模块

解决“没报出来、但后来被证实有问题”的漏报场景——这类样本无法从已建复核任务里
反推得到（因为当时根本没报高等级、也就没建复核）。本模块主动从**正常/关注级**
的历史预测里回溯，结合三类后验证据识别真实漏报：

1. 复核/维修记录：候选预测之后的后验窗口内，同节点出现被确认异常/维修完成/升级的复核；
2. 后续预测升级：候选预测之后，同节点后续预测升级到检查级及以上；
3. 历史状态回放：用候选预测之后的真实数据回放重算判级，若应报却当时判为正常/关注级。

命中即标记为漏报样本，可回流给算法组，并可自动创建带证据的重训任务。

设计说明:
- replay_should_alarm / detect_escalation / summarize_backtrack 为纯函数，便于单测；
- 数据读取与持久化封装在服务方法，数据库不可用时安全降级（返回空结果）。

使用示例:
    from app.services.false_negative_service import FalseNegativeService
    svc = FalseNegativeService()
    result = svc.backtrack_node('螺栓', '1001')
"""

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


# 预警等级标签 -> 状态码（与 bolt_lstm.STATUS_LABELS 对应，本地定义避免依赖 torch）
PW_TYPE_TO_CODE = {
    '正常': 0,
    '关注级预警': 1,
    '检查级预警': 2,
    '紧急级预警': 3,
    '故障': 4,
}

# 复核结论中代表“确实有问题”的取值
POSITIVE_CONCLUSIONS = {'true_positive', 'escalated'}
# 复核处理状态中代表“确实有问题”的取值
POSITIVE_REVIEW_STATUSES = {'confirmed_anomaly', 'repaired'}


def replay_should_alarm(
    data: np.ndarray,
    min_normal: float,
    max_normal: float,
    alarm_status_code: int = 2
) -> Dict[str, Any]:
    """
    历史状态回放：用一段（后验）真实数据重算判级，判断“当时是否本应报警”。

    判级规则与训练标签/规则预测保持一致（基于均值相对安全区间的偏离）：
        <0.5或>1.5倍区间 -> 4 故障
        <0.7或>1.3倍区间 -> 3 紧急级
        <0.9或>1.1倍区间 -> 2 检查级
        <min或>max       -> 1 关注级
        其余             -> 0 正常

    Args:
        data: 后验窗口内的预紧力数据
        min_normal / max_normal: 安全区间
        alarm_status_code: 达到该状态码及以上视为“本应报警”

    Returns:
        Dict: {replay_code, should_alarm, mean}
    """
    arr = np.asarray(data, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {'replay_code': 0, 'should_alarm': False, 'mean': None}

    mean = float(np.mean(arr))
    if mean < min_normal * 0.5 or mean > max_normal * 1.5:
        code = 4
    elif mean < min_normal * 0.7 or mean > max_normal * 1.3:
        code = 3
    elif mean < min_normal * 0.9 or mean > max_normal * 1.1:
        code = 2
    elif mean < min_normal or mean > max_normal:
        code = 1
    else:
        code = 0

    return {
        'replay_code': code,
        'should_alarm': code >= alarm_status_code,
        'mean': round(mean, 2),
    }


def detect_escalation(
    followup_codes: List[int],
    escalation_status_code: int = 2
) -> Dict[str, Any]:
    """
    检测后续预测是否升级（纯函数）。

    Args:
        followup_codes: 候选预测之后、后验窗口内同节点的后续预测状态码序列
        escalation_status_code: 达到该码及以上视为升级

    Returns:
        Dict: {escalated, max_code, count_high}
    """
    if not followup_codes:
        return {'escalated': False, 'max_code': None, 'count_high': 0}
    max_code = max(followup_codes)
    count_high = sum(1 for c in followup_codes if c >= escalation_status_code)
    return {
        'escalated': max_code >= escalation_status_code,
        'max_code': max_code,
        'count_high': count_high,
    }


def summarize_backtrack(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    汇总回溯结果（纯函数）：漏报数、漏报率、按证据来源计数。

    Args:
        candidates: 每个候选的判定结果列表，含 'is_false_negative' 与 'evidence_sources'

    Returns:
        Dict: 汇总统计
    """
    total = len(candidates)
    fns = [c for c in candidates if c.get('is_false_negative')]
    by_source = {'review': 0, 'followup': 0, 'replay': 0}
    for c in fns:
        for s in c.get('evidence_sources', []):
            if s in by_source:
                by_source[s] += 1
    return {
        'total_candidates': total,
        'false_negative_count': len(fns),
        'false_negative_rate': round(len(fns) / total, 4) if total else 0.0,
        'by_source': by_source,
    }


class FalseNegativeService:
    """
    漏报回溯服务类

    Attributes:
        cfg: false_negative_backtrack 配置
        thresholds: 预紧力安全区间
    """

    def __init__(self):
        self.cfg = config.get('false_negative_backtrack', {}) or {}
        self.source_codes = set(self.cfg.get('source_status_codes', [0, 1]))
        self.window_days = self.cfg.get('posterior_window_days', 14)
        self.use_review = self.cfg.get('use_review_records', True)
        self.use_followup = self.cfg.get('use_followup_predictions', True)
        self.use_replay = self.cfg.get('use_state_replay', True)
        self.escalation_code = self.cfg.get('escalation_status_code', 2)
        self.replay_alarm_code = self.cfg.get('replay_alarm_status_code', 2)
        self.max_candidates = self.cfg.get('max_candidates_per_node', 200)
        self.auto_retrain = self.cfg.get('auto_retrain_on_hit', True)
        self.high_fn_rate = self.cfg.get('high_fn_rate_threshold', 0.10)
        self.thresholds = config.get('risk_assessment.preload_thresholds', {
            'min_normal': 400, 'max_normal': 800
        })
        logger.info("漏报回溯服务初始化完成")

    # ==================== 主流程 ====================

    def backtrack_node(
        self,
        node_type: str,
        node_id: str,
        auto_retrain: Optional[bool] = None
    ) -> Dict[str, Any]:
        """
        对单个节点执行漏报回溯。

        Returns:
            Dict: 汇总 + 漏报样本列表 + 是否触发重训
        """
        auto_retrain = self.auto_retrain if auto_retrain is None else auto_retrain
        candidates = self._load_candidates(node_type, node_id)

        results = []
        for cand in candidates:
            verdict = self._evaluate_candidate(node_type, node_id, cand)
            results.append(verdict)

        summary = summarize_backtrack(results)
        false_negatives = [r for r in results if r['is_false_negative']]

        need_retrain = (
            summary['false_negative_count'] > 0 and auto_retrain
        )

        out = {
            'node_type': node_type,
            'node_id': str(node_id),
            'summary': summary,
            'false_negatives': false_negatives,
            'need_retrain': need_retrain,
            'analyzed_at': datetime.now().isoformat(),
        }

        if need_retrain:
            self._create_retrain_task(node_type, node_id, summary, false_negatives)

        return out

    def backtrack_all(self, node_type: str = 'bolt') -> Dict[str, Any]:
        """批量回溯所有节点（供调度器/接口调用）"""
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
            return {'total': 0, 'nodes_with_fn': 0, 'false_negative_total': 0}

        nodes_with_fn = 0
        fn_total = 0
        for nid in node_ids:
            try:
                r = self.backtrack_node(nt, str(nid))
                fn = r['summary']['false_negative_count']
                if fn > 0:
                    nodes_with_fn += 1
                    fn_total += fn
            except Exception as e:
                logger.error(f"节点 {nid} 漏报回溯失败: {e}")
        return {
            'total': len(node_ids),
            'nodes_with_fn': nodes_with_fn,
            'false_negative_total': fn_total,
        }

    # ==================== 单候选判定 ====================

    def _evaluate_candidate(
        self,
        node_type: str,
        node_id: str,
        cand: Dict[str, Any]
    ) -> Dict[str, Any]:
        """对单条候选（正常/关注级预测）综合三类后验证据判断是否漏报"""
        pred_time = cand['create_time']
        window_end = pred_time + timedelta(days=self.window_days)

        evidence_sources = []
        evidence_detail = {}

        # 证据1：后验窗口内的复核记录被确认异常/维修/升级
        if self.use_review:
            rev = self._check_posterior_reviews(node_type, node_id, pred_time, window_end)
            if rev['hit']:
                evidence_sources.append('review')
            evidence_detail['review'] = rev

        # 证据2：后续预测升级到检查级及以上
        if self.use_followup:
            codes = self._get_followup_codes(node_type, node_id, pred_time, window_end)
            esc = detect_escalation(codes, self.escalation_code)
            if esc['escalated']:
                evidence_sources.append('followup')
            evidence_detail['followup'] = esc

        # 证据3：历史状态回放
        if self.use_replay:
            data = self._get_window_ptf(node_type, node_id, pred_time, window_end)
            replay = replay_should_alarm(
                data,
                self.thresholds.get('min_normal', 400),
                self.thresholds.get('max_normal', 800),
                self.replay_alarm_code,
            )
            if replay['should_alarm']:
                evidence_sources.append('replay')
            evidence_detail['replay'] = replay

        is_fn = len(evidence_sources) > 0

        return {
            'prediction_id': cand.get('id'),
            'node_type': node_type,
            'node_id': str(node_id),
            'original_pw_type': cand.get('pw_type'),
            'original_status_code': PW_TYPE_TO_CODE.get(cand.get('pw_type'), 0),
            'original_confidence': cand.get('confidence'),
            'prediction_time': pred_time.isoformat() if isinstance(pred_time, datetime) else pred_time,
            'model_id': cand.get('model_id'),
            'model_version': cand.get('model_version'),
            'is_false_negative': is_fn,
            'evidence_sources': evidence_sources,
            'evidence_detail': evidence_detail,
        }

    # ==================== 数据读取（DB 降级安全） ====================

    def _load_candidates(self, node_type: str, node_id: str) -> List[Dict[str, Any]]:
        """读取该节点“正常/关注级”的历史预测作为漏报候选"""
        try:
            from app.utils.database import get_db, AbnormalPrediction
            from sqlalchemy import text
            with get_db() as db:
                if db is None:
                    return []
                if node_type in ('螺栓', 'bolt'):
                    cond = "node_type='螺栓' AND bolt_id = :nid"
                else:
                    cond = "node_type='法兰面' AND flm_id = :nid"
                rows = db.execute(text(f"""
                    SELECT id, pw_type, confidence, risk_score, model_id, model_version, create_time
                    FROM sci_abnormal_prediction
                    WHERE {cond}
                    ORDER BY create_time ASC
                    LIMIT :lim
                """), {'nid': str(node_id), 'lim': self.max_candidates}).fetchall()
                out = []
                for r in rows:
                    code = PW_TYPE_TO_CODE.get(r[1], 0)
                    if code in self.source_codes:
                        out.append({
                            'id': r[0], 'pw_type': r[1], 'confidence': r[2],
                            'risk_score': r[3], 'model_id': r[4],
                            'model_version': r[5], 'create_time': _as_dt(r[6]),
                        })
                return out
        except Exception as e:
            logger.warning(f"读取漏报候选失败（已降级）: {e}")
            return []

    def _check_posterior_reviews(
        self, node_type: str, node_id: str,
        start: datetime, end: datetime
    ) -> Dict[str, Any]:
        """检查后验窗口内是否存在被确认有问题的复核记录"""
        try:
            from app.utils.database import get_db, ReviewTask
            from sqlalchemy import text
            with get_db() as db:
                if db is None:
                    return {'hit': False, 'count': 0}
                rows = db.execute(text("""
                    SELECT conclusion, status FROM sci_review_task
                    WHERE node_type = :nt AND node_id = :nid
                        AND create_time >= :start AND create_time <= :end
                """), {'nt': node_type, 'nid': str(node_id),
                       'start': start, 'end': end}).fetchall()
                hit = any(
                    (r[0] in POSITIVE_CONCLUSIONS) or (r[1] in POSITIVE_REVIEW_STATUSES)
                    for r in rows
                )
                return {'hit': hit, 'count': len(rows)}
        except Exception as e:
            logger.warning(f"检查后验复核失败（已降级）: {e}")
            return {'hit': False, 'count': 0}

    def _get_followup_codes(
        self, node_type: str, node_id: str,
        start: datetime, end: datetime
    ) -> List[int]:
        """获取后验窗口内同节点后续预测的状态码序列"""
        try:
            from app.utils.database import get_db
            from sqlalchemy import text
            with get_db() as db:
                if db is None:
                    return []
                if node_type in ('螺栓', 'bolt'):
                    cond = "node_type='螺栓' AND bolt_id = :nid"
                else:
                    cond = "node_type='法兰面' AND flm_id = :nid"
                rows = db.execute(text(f"""
                    SELECT pw_type FROM sci_abnormal_prediction
                    WHERE {cond} AND create_time > :start AND create_time <= :end
                    ORDER BY create_time ASC
                """), {'nid': str(node_id), 'start': start, 'end': end}).fetchall()
                return [PW_TYPE_TO_CODE.get(r[0], 0) for r in rows]
        except Exception as e:
            logger.warning(f"读取后续预测失败（已降级）: {e}")
            return []

    def _get_window_ptf(
        self, node_type: str, node_id: str,
        start: datetime, end: datetime
    ) -> np.ndarray:
        """读取后验窗口内的原始预紧力数据用于状态回放"""
        try:
            from app.utils.database import get_db
            from sqlalchemy import text
            with get_db() as db:
                if db is None:
                    return np.array([])
                if node_type in ('螺栓', 'bolt'):
                    rows = db.execute(text("""
                        SELECT ptf FROM sc_bolt_data
                        WHERE sensor_id = :nid AND create_time > :start AND create_time <= :end
                        ORDER BY create_time ASC
                    """), {'nid': node_id, 'start': start, 'end': end}).fetchall()
                else:
                    rows = db.execute(text("""
                        SELECT ptf FROM sc_bolt_data
                        WHERE CONCAT(collector_id,'-',splitter_num,'-',position) = :nid
                            AND create_time > :start AND create_time <= :end
                        ORDER BY create_time ASC
                    """), {'nid': node_id, 'start': start, 'end': end}).fetchall()
                return np.array([r[0] for r in rows if r[0] is not None], dtype=float)
        except Exception as e:
            logger.warning(f"读取回放数据失败（已降级）: {e}")
            return np.array([])

    # ==================== 重训任务 ====================

    def _create_retrain_task(
        self,
        node_type: str,
        node_id: str,
        summary: Dict[str, Any],
        false_negatives: List[Dict[str, Any]]
    ) -> None:
        """命中漏报时创建带证据的重训任务（漏报升级倾向重训）"""
        try:
            from app.services.review_service import ReviewService
            model_type = 'bolt' if node_type in ('螺栓', 'bolt') else 'flange'
            fn_rate = summary['false_negative_rate']
            priority = 'high' if fn_rate >= self.high_fn_rate else 'medium'
            ReviewService().create_retrain_task(
                model_type=model_type,
                node_type=node_type,
                node_id=node_id,
                reason='false_negative',
                source_ref=None,
                priority=priority,
                detail={
                    'trigger': 'false_negative_backtrack',
                    'summary': summary,
                    'sample_prediction_ids': [
                        fn.get('prediction_id') for fn in false_negatives
                    ][:50],
                    'recommended_action': 'retrain',
                    'reason_text': (
                        f"漏报回溯命中{summary['false_negative_count']}个样本"
                        f"(漏报率{fn_rate * 100:.1f}%)，模型漏掉了真实风险，建议重训"
                    ),
                }
            )
            logger.info(f"漏报回溯触发重训任务: {node_type} {node_id} "
                        f"fn={summary['false_negative_count']}")
        except Exception as e:
            logger.warning(f"创建漏报重训任务失败（已降级）: {e}")

    def get_false_negative_samples(
        self, node_type: str = 'bolt', limit_nodes: int = 200
    ) -> List[Dict[str, Any]]:
        """
        汇总所有节点的真实漏报样本（供 ReviewService 回流样本整合）。
        """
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
            return []

        samples: List[Dict[str, Any]] = []
        for nid in node_ids[:limit_nodes]:
            try:
                r = self.backtrack_node(nt, str(nid), auto_retrain=False)
                samples.extend(r['false_negatives'])
            except Exception as e:
                logger.error(f"节点 {nid} 漏报样本提取失败: {e}")
        return samples
