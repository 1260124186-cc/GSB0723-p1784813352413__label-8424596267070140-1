"""
告警复核闭环服务模块

将“高等级结果写一条预测记录就结束”升级为可跟踪、可回流的复核闭环。

主要功能:
1. 高等级预测结果（检查级/紧急级/故障）自动创建复核任务
2. 复核状态机流转：
   待复核 -> 已受理 -> 现场检查中 -> 已确认异常/已确认误报 -> 已完成维修 -> 已关闭
3. 复核结论沉淀为可回流样本（真异常/误报/升级为更严重问题）
4. 筛选误报样本、漏报样本、高价值难例，供模型分析使用
5. 复核结论回流时可自动生成重训任务

设计说明:
- 复核状态与合法流转在 REVIEW_STATUS / ALLOWED_TRANSITIONS 中集中定义，
  can_transition 为纯函数便于测试。
- 数据库不可用时创建/更新降级为内存存储，API 不受影响。

使用示例:
    from app.services.review_service import ReviewService

    svc = ReviewService()
    svc.create_review_task(prediction_id=1, node_type='螺栓', node_id='1001',
                           pw_type='检查级预警', confidence=0.66, risk_score=4.2,
                           diagnosis='...', rec_measures='加强巡检')
"""

import json
from datetime import datetime
from typing import Dict, List, Optional, Any

from loguru import logger

from app.utils.config import config


# ==================== 复核状态机 ====================

STATUS_PENDING = 'pending_review'          # 待复核
STATUS_ACKNOWLEDGED = 'acknowledged'       # 已受理
STATUS_INSPECTING = 'inspecting'           # 现场检查中
STATUS_CONFIRMED_ANOMALY = 'confirmed_anomaly'          # 已确认异常
STATUS_CONFIRMED_FALSE = 'confirmed_false_alarm'        # 已确认误报
STATUS_REPAIRED = 'repaired'               # 已完成维修
STATUS_CLOSED = 'closed'                   # 已关闭

# 中文展示映射
STATUS_LABELS_CN = {
    STATUS_PENDING: '待复核',
    STATUS_ACKNOWLEDGED: '已受理',
    STATUS_INSPECTING: '现场检查中',
    STATUS_CONFIRMED_ANOMALY: '已确认异常',
    STATUS_CONFIRMED_FALSE: '已确认误报',
    STATUS_REPAIRED: '已完成维修',
    STATUS_CLOSED: '已关闭',
}

# 合法状态流转
ALLOWED_TRANSITIONS = {
    STATUS_PENDING: {STATUS_ACKNOWLEDGED, STATUS_CONFIRMED_FALSE, STATUS_CLOSED},
    STATUS_ACKNOWLEDGED: {STATUS_INSPECTING, STATUS_CONFIRMED_FALSE, STATUS_CLOSED},
    STATUS_INSPECTING: {STATUS_CONFIRMED_ANOMALY, STATUS_CONFIRMED_FALSE, STATUS_CLOSED},
    STATUS_CONFIRMED_ANOMALY: {STATUS_REPAIRED, STATUS_CLOSED},
    STATUS_CONFIRMED_FALSE: {STATUS_CLOSED},
    STATUS_REPAIRED: {STATUS_CLOSED},
    STATUS_CLOSED: set(),
}

# 复核结论
CONCLUSION_TRUE_POSITIVE = 'true_positive'   # 真异常
CONCLUSION_FALSE_POSITIVE = 'false_positive'  # 误报
CONCLUSION_ESCALATED = 'escalated'            # 升级为更严重问题


def can_transition(current: str, target: str) -> bool:
    """判断状态流转是否合法（纯函数）"""
    return target in ALLOWED_TRANSITIONS.get(current, set())


def infer_conclusion(status: str) -> Optional[str]:
    """根据处理状态推断复核结论"""
    if status == STATUS_CONFIRMED_FALSE:
        return CONCLUSION_FALSE_POSITIVE
    if status in (STATUS_CONFIRMED_ANOMALY, STATUS_REPAIRED):
        return CONCLUSION_TRUE_POSITIVE
    return None


class ReviewService:
    """
    告警复核闭环服务类

    Attributes:
        cfg: review 配置
        trigger_codes: 触发复核的状态码集合
        hard_range: 高价值难例置信度区间
    """

    _memory_tasks: List[Dict[str, Any]] = []
    _memory_retrain: List[Dict[str, Any]] = []
    _memory_seq = {'task': 0, 'retrain': 0}

    def __init__(self):
        self.cfg = config.get('review', {}) or {}
        self.trigger_codes = set(self.cfg.get('trigger_status_codes', [2, 3, 4]))
        self.feedback_to_retrain = self.cfg.get('feedback_to_retrain', True)
        self.hard_range = self.cfg.get('hard_example_confidence_range', [0.4, 0.7])
        logger.info("告警复核闭环服务初始化完成")

    def should_create_review(self, status_code: int) -> bool:
        """判断某预测状态码是否需要创建复核任务"""
        return status_code in self.trigger_codes

    # ==================== 创建复核任务 ====================

    def create_review_task(
        self,
        prediction_id: Optional[int],
        node_type: str,
        node_id: str,
        pw_type: str,
        confidence: float,
        risk_score: float,
        diagnosis: str = "",
        rec_measures: str = "",
        prediction_time: Optional[datetime] = None
    ) -> Dict[str, Any]:
        """
        创建一条复核任务

        Returns:
            Dict: 复核任务信息（含 id）
        """
        prediction_time = prediction_time or datetime.now()
        record = {
            'prediction_id': prediction_id,
            'node_type': node_type,
            'node_id': str(node_id),
            'prediction_time': prediction_time.isoformat()
            if isinstance(prediction_time, datetime) else prediction_time,
            'pw_type': pw_type,
            'confidence': round(float(confidence), 4),
            'risk_score': round(float(risk_score), 2),
            'diagnosis': diagnosis,
            'rec_measures': rec_measures,
            'status': STATUS_PENDING,
            'status_cn': STATUS_LABELS_CN[STATUS_PENDING],
            'reviewer': None,
            'reviewed_at': None,
            'conclusion': None,
            'field_note': None,
            'label_feedback': None,
        }

        try:
            from app.utils.database import get_db, ReviewTask
            with get_db() as db:
                if db is None:
                    raise RuntimeError("数据库不可用")
                row = ReviewTask(
                    prediction_id=prediction_id,
                    node_type=node_type,
                    node_id=str(node_id),
                    prediction_time=prediction_time,
                    pw_type=pw_type,
                    confidence=record['confidence'],
                    risk_score=record['risk_score'],
                    diagnosis=diagnosis,
                    rec_measures=rec_measures,
                    status=STATUS_PENDING,
                    create_time=datetime.now()
                )
                db.add(row)
                db.flush()
                record['id'] = row.id
                db.commit()
                logger.info(f"复核任务已创建: id={record['id']} {node_type} {node_id} {pw_type}")
                return record
        except Exception as e:
            logger.warning(f"复核任务入库失败（降级到内存）: {e}")

        self._memory_seq['task'] += 1
        record['id'] = self._memory_seq['task']
        self._memory_tasks.append(dict(record))
        return record

    # ==================== 提交复核结论 ====================

    def submit_review(
        self,
        task_id: int,
        target_status: str,
        reviewer: str,
        conclusion: Optional[str] = None,
        field_note: Optional[str] = None,
        label_feedback: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        提交/推进复核结论，驱动状态机流转

        Args:
            task_id: 复核任务ID
            target_status: 目标状态
            reviewer: 复核人
            conclusion: 复核结论（不传则按目标状态自动推断）
            field_note: 现场备注
            label_feedback: 回流标签（如真实等级）

        Returns:
            Dict: {success, message, task}
        """
        if target_status not in STATUS_LABELS_CN:
            return {'success': False, 'message': f'非法状态: {target_status}', 'task': None}

        task = self._load_task(task_id)
        if task is None:
            return {'success': False, 'message': '复核任务不存在', 'task': None}

        current = task['status']
        if not can_transition(current, target_status):
            return {
                'success': False,
                'message': f'非法状态流转: {STATUS_LABELS_CN.get(current, current)} '
                           f'-> {STATUS_LABELS_CN.get(target_status, target_status)}',
                'task': task
            }

        conclusion = conclusion or infer_conclusion(target_status)
        # 若本次流转未推断出结论（如关闭），保留已有结论，避免覆盖
        if conclusion is None:
            conclusion = task.get('conclusion')
        updates = {
            'status': target_status,
            'reviewer': reviewer,
            'reviewed_at': datetime.now(),
            'conclusion': conclusion,
            'field_note': field_note,
            'label_feedback': label_feedback,
        }
        # 未显式传入的备注/回流标签不覆盖已有值
        if field_note is None:
            updates.pop('field_note')
        if label_feedback is None:
            updates.pop('label_feedback')
        updated = self._update_task(task_id, updates)

        # 结论达成时回流：可自动生成重训任务
        if conclusion in (CONCLUSION_FALSE_POSITIVE, CONCLUSION_ESCALATED) \
                and self.feedback_to_retrain:
            try:
                model_type = 'bolt' if task['node_type'] in ('螺栓', 'bolt') else 'flange'
                self.create_retrain_task(
                    model_type=model_type,
                    node_type=task['node_type'],
                    node_id=task['node_id'],
                    reason='review',
                    source_ref=str(task_id),
                    priority='high' if conclusion == CONCLUSION_ESCALATED else 'medium',
                    detail={
                        'conclusion': conclusion,
                        'pw_type': task.get('pw_type'),
                        'label_feedback': label_feedback,
                    }
                )
            except Exception as e:
                logger.warning(f"复核回流重训任务创建失败（已降级）: {e}")

        return {
            'success': True,
            'message': f'已流转至{STATUS_LABELS_CN[target_status]}',
            'task': updated
        }

    def _load_task(self, task_id: int) -> Optional[Dict[str, Any]]:
        """加载单条复核任务"""
        try:
            from app.utils.database import get_db, ReviewTask
            with get_db() as db:
                if db is None:
                    raise RuntimeError("数据库不可用")
                row = db.query(ReviewTask).filter(ReviewTask.id == task_id).first()
                return self._row_to_dict(row) if row else None
        except Exception as e:
            logger.warning(f"加载复核任务失败（降级到内存）: {e}")
        for t in self._memory_tasks:
            if t['id'] == task_id:
                return dict(t)
        return None

    def _update_task(self, task_id: int, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """更新复核任务"""
        try:
            from app.utils.database import get_db, ReviewTask
            with get_db() as db:
                if db is None:
                    raise RuntimeError("数据库不可用")
                row = db.query(ReviewTask).filter(ReviewTask.id == task_id).first()
                if row is None:
                    return None
                for k, v in updates.items():
                    setattr(row, k, v)
                db.commit()
                return self._row_to_dict(row)
        except Exception as e:
            logger.warning(f"更新复核任务失败（降级到内存）: {e}")
        for t in self._memory_tasks:
            if t['id'] == task_id:
                for k, v in updates.items():
                    t[k] = v.isoformat() if isinstance(v, datetime) else v
                t['status_cn'] = STATUS_LABELS_CN.get(t['status'], t['status'])
                return dict(t)
        return None

    # ==================== 查询 ====================

    def list_tasks(
        self,
        status: Optional[str] = None,
        node_type: Optional[str] = None,
        node_id: Optional[str] = None,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """查询复核任务列表"""
        try:
            from app.utils.database import get_db, ReviewTask
            with get_db() as db:
                if db is None:
                    raise RuntimeError("数据库不可用")
                query = db.query(ReviewTask)
                if status:
                    query = query.filter(ReviewTask.status == status)
                if node_type:
                    query = query.filter(ReviewTask.node_type == node_type)
                if node_id:
                    query = query.filter(ReviewTask.node_id == str(node_id))
                rows = query.order_by(ReviewTask.create_time.desc()).limit(limit).all()
                return [self._row_to_dict(r) for r in rows]
        except Exception as e:
            logger.warning(f"查询复核任务失败（降级到内存）: {e}")
        tasks = self._memory_tasks
        if status:
            tasks = [t for t in tasks if t['status'] == status]
        if node_type:
            tasks = [t for t in tasks if t['node_type'] == node_type]
        if node_id:
            tasks = [t for t in tasks if t['node_id'] == str(node_id)]
        return [dict(t) for t in tasks[-limit:][::-1]]

    def get_feedback_samples(
        self, sample_type: str = 'all', include_backtrack: bool = True
    ) -> Dict[str, Any]:
        """
        提取可回流样本：误报 / 漏报 / 高价值难例

        - 误报：复核结论为 false_positive 的已建复核任务
        - 漏报：整合两路来源——(1) 复核中被现场确认升级(escalated)的任务；
          (2) 漏报回溯机制从“正常/关注级”结果里识别出的、后续被证实有问题的样本
          （这类样本当时没报高等级、不会有复核任务，只能靠回溯抓到）
        - 高价值难例：置信度落在不确定区间的任务

        Args:
            sample_type: false_positive / false_negative / hard_example / all
            include_backtrack: 漏报是否整合漏报回溯结果（默认整合）

        Returns:
            Dict: 分类样本
        """
        tasks = self.list_tasks(limit=1000)
        low, high = self.hard_range

        false_positives = [
            t for t in tasks if t.get('conclusion') == CONCLUSION_FALSE_POSITIVE
        ]
        # 漏报来源1：复核中被确认升级为更严重问题
        escalated = [
            t for t in tasks if t.get('conclusion') == CONCLUSION_ESCALATED
        ]
        for t in escalated:
            t['fn_source'] = 'review_escalated'

        # 漏报来源2：漏报回溯（正常/关注级里后续被证实有问题的样本）
        backtracked = []
        if include_backtrack:
            try:
                from app.services.false_negative_service import FalseNegativeService
                fn_svc = FalseNegativeService()
                for mt in ('bolt', 'flange'):
                    for s in fn_svc.get_false_negative_samples(node_type=mt):
                        s['fn_source'] = 'backtrack'
                        backtracked.append(s)
            except Exception as e:
                logger.warning(f"整合漏报回溯样本失败（已降级）: {e}")

        false_negatives = escalated + backtracked
        # 高价值难例：置信度落在不确定区间的任务
        hard_examples = [
            t for t in tasks
            if t.get('confidence') is not None and low <= t['confidence'] <= high
        ]

        result = {
            'false_positive': false_positives,
            'false_negative': false_negatives,
            'hard_example': hard_examples,
            'counts': {
                'false_positive': len(false_positives),
                'false_negative': len(false_negatives),
                'false_negative_from_review': len(escalated),
                'false_negative_from_backtrack': len(backtracked),
                'hard_example': len(hard_examples),
            }
        }
        if sample_type != 'all':
            return {sample_type: result.get(sample_type, []),
                    'counts': result['counts']}
        return result

    # ==================== 重训任务 ====================

    def create_retrain_task(
        self,
        model_type: str,
        node_type: str,
        node_id: str,
        reason: str,
        source_ref: Optional[str] = None,
        priority: str = 'medium',
        detail: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """创建重训任务（漂移/复核回流/手动均可复用）"""
        record = {
            'model_type': model_type,
            'node_type': node_type,
            'node_id': str(node_id),
            'reason': reason,
            'source_ref': source_ref,
            'priority': priority,
            'status': 'pending',
            'detail': detail or {},
        }
        try:
            from app.utils.database import get_db, RetrainTask
            with get_db() as db:
                if db is None:
                    raise RuntimeError("数据库不可用")
                row = RetrainTask(
                    model_type=model_type,
                    node_type=node_type,
                    node_id=str(node_id),
                    reason=reason,
                    source_ref=source_ref,
                    priority=priority,
                    status='pending',
                    detail=json.dumps(detail or {}, ensure_ascii=False),
                    create_time=datetime.now()
                )
                db.add(row)
                db.flush()
                record['id'] = row.id
                db.commit()
                return record
        except Exception as e:
            logger.warning(f"重训任务入库失败（降级到内存）: {e}")
        self._memory_seq['retrain'] += 1
        record['id'] = self._memory_seq['retrain']
        self._memory_retrain.append(dict(record))
        return record

    def list_retrain_tasks(
        self,
        status: Optional[str] = None,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """查询重训任务"""
        try:
            from app.utils.database import get_db, RetrainTask
            with get_db() as db:
                if db is None:
                    raise RuntimeError("数据库不可用")
                query = db.query(RetrainTask)
                if status:
                    query = query.filter(RetrainTask.status == status)
                rows = query.order_by(RetrainTask.create_time.desc()).limit(limit).all()
                return [self._retrain_row_to_dict(r) for r in rows]
        except Exception as e:
            logger.warning(f"查询重训任务失败（降级到内存）: {e}")
        tasks = self._memory_retrain
        if status:
            tasks = [t for t in tasks if t['status'] == status]
        return [dict(t) for t in tasks[-limit:][::-1]]

    # ==================== 序列化辅助 ====================

    @staticmethod
    def _row_to_dict(r) -> Dict[str, Any]:
        return {
            'id': r.id,
            'prediction_id': r.prediction_id,
            'node_type': r.node_type,
            'node_id': r.node_id,
            'prediction_time': r.prediction_time.isoformat() if r.prediction_time else None,
            'pw_type': r.pw_type,
            'confidence': r.confidence,
            'risk_score': r.risk_score,
            'diagnosis': r.diagnosis,
            'rec_measures': r.rec_measures,
            'status': r.status,
            'status_cn': STATUS_LABELS_CN.get(r.status, r.status),
            'reviewer': r.reviewer,
            'reviewed_at': r.reviewed_at.isoformat() if r.reviewed_at else None,
            'conclusion': r.conclusion,
            'field_note': r.field_note,
            'label_feedback': r.label_feedback,
            'create_time': r.create_time.isoformat() if r.create_time else None,
        }

    @staticmethod
    def _retrain_row_to_dict(r) -> Dict[str, Any]:
        try:
            detail = json.loads(r.detail) if r.detail else {}
        except Exception:
            detail = {}
        return {
            'id': r.id,
            'model_type': r.model_type,
            'node_type': r.node_type,
            'node_id': r.node_id,
            'reason': r.reason,
            'source_ref': r.source_ref,
            'priority': r.priority,
            'status': r.status,
            'detail': detail,
            'create_time': r.create_time.isoformat() if r.create_time else None,
        }
