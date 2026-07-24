"""
告警复核闭环服务模块

当系统产出检查级及以上预警时自动创建复核任务，并支持运维人员
从待复核一路流转到已关闭。复核结论会沉淀为可回流的标签数据，
供后续模型迭代使用，并支持筛出误报、漏报、高价值难例。

处理状态:
    pending             - 待复核
    accepted            - 已受理
    checking            - 现场检查中
    confirmed_anomaly   - 已确认异常
    confirmed_false     - 已确认误报
    repair_done         - 已完成维修
    closed              - 已关闭

回流标签 ground_truth_label:
    true_anomaly / false_alarm / missed / severe / normal

使用示例:
    from app.services.review_service import ReviewService

    svc = ReviewService()
    task = svc.create_from_prediction(prediction_id=123, node_type='bolt', ...)
    svc.transition(task_id=1, to_status='accepted', reviewer='zhangsan')
    svc.submit_conclusion(1, ground_truth_label='false_alarm', conclusion='传感器松动')
    samples = svc.list_samples(sample_type='false_alarm')
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any

from loguru import logger
from sqlalchemy import and_

from app.utils.config import config
from app.utils.database import (
    get_db, db_manager, ReviewTask, AbnormalPrediction
)


class ReviewService:
    """
    告警复核闭环服务
    """

    STATUS_LABELS = {
        'pending': '待复核',
        'accepted': '已受理',
        'checking': '现场检查中',
        'confirmed_anomaly': '已确认异常',
        'confirmed_false': '已确认误报',
        'repair_done': '已完成维修',
        'closed': '已关闭',
    }

    def __init__(self):
        self.cfg = config.get('review', {})
        self.enabled = self.cfg.get('enabled', True)
        self.auto_codes = set(self.cfg.get('auto_create_status_codes', [2, 3, 4]))
        self.allowed_transitions = self.cfg.get('allowed_transitions', {
            'pending': ['accepted', 'closed'],
            'accepted': ['checking', 'closed'],
            'checking': ['confirmed_anomaly', 'confirmed_false', 'closed'],
            'confirmed_anomaly': ['repair_done', 'closed'],
            'confirmed_false': ['closed'],
            'repair_done': ['closed'],
        })
        self.high_value_rules = self.cfg.get('high_value_rules', {})

    # ==================== 创建 ====================

    def create_from_prediction(
        self,
        prediction_id: Optional[int],
        node_type: str,
        node_id: str,
        predict_time: Optional[datetime],
        predict_status: Optional[str],
        status_code: Optional[int],
        confidence: Optional[float],
        risk_score: Optional[float],
        diagnosis: Optional[str],
        recommendation: Optional[str],
        model_version_id: Optional[int] = None,
        diagnostic_report_id: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        基于预测结果自动创建复核任务。
        仅当 status_code 在 auto_create_status_codes 中且数据库可用时才创建。
        """
        if not self.enabled:
            return None
        if status_code is None or status_code not in self.auto_codes:
            return None
        if not db_manager.is_connected():
            logger.info(f"数据库不可用，跳过复核任务创建: {node_type}/{node_id}")
            return None

        try:
            with get_db() as db:
                if db is None:
                    return None
                # 幂等：同一 prediction_id 不重复创建
                if prediction_id is not None:
                    existing = db.query(ReviewTask).filter(
                        ReviewTask.prediction_id == prediction_id
                    ).first()
                    if existing:
                        return self._to_dict(existing)

                task = ReviewTask(
                    prediction_id=prediction_id,
                    node_type=node_type,
                    node_id=str(node_id),
                    predict_time=predict_time,
                    predict_status=predict_status,
                    status_code=status_code,
                    confidence=confidence,
                    risk_score=risk_score,
                    diagnosis=(diagnosis or '')[:900],
                    recommendation=(recommendation or '')[:900],
                    model_version_id=model_version_id,
                    review_status='pending',
                    diagnostic_report_id=diagnostic_report_id,
                    created_at=datetime.now(),
                    updated_at=datetime.now(),
                )
                db.add(task)
                db.flush()
                logger.info(f"已创建复核任务: id={task.id} {node_type}/{node_id} "
                            f"status_code={status_code}")
                return self._to_dict(task)
        except Exception as e:
            logger.error(f"创建复核任务失败: {e}")
            return None

    def create_manual_missed(
        self,
        node_type: str,
        node_id: str,
        detect_time: Optional[datetime] = None,
        description: Optional[str] = None,
        actual_status_code: int = 2,
        reporter: Optional[str] = None,
        model_version_id: Optional[int] = None,
        diagnostic_report_id: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        人工补录漏报：模型当时预测为正常/关注级，但现场发现实际存在异常。

        这会创建一条特殊的复核任务：
        - predict_status 为 '正常'（模型漏报了）
        - status_code 为实际发现的异常等级
        - ground_truth_label 预设为 'missed'
        - review_status 直接设为 'confirmed_anomaly'（因为是现场发现的）
        - is_high_value 自动标记为 True（漏报是高价值难例）

        Args:
            node_type: bolt/flange
            node_id: 节点ID
            detect_time: 现场发现异常的时间
            description: 异常描述
            actual_status_code: 实际异常等级（2=检查级,3=紧急级,4=故障）
            reporter: 报告人
            model_version_id: 关联的模型版本ID
            diagnostic_report_id: 关联的诊断报告ID
        """
        if not self.enabled:
            return None
        if not db_manager.is_connected():
            logger.info("数据库不可用，跳过漏报补录")
            return None

        if actual_status_code < 2:
            actual_status_code = 2  # 至少为检查级预警才算漏报

        try:
            with get_db() as db:
                if db is None:
                    return None
                now = datetime.now()
                task = ReviewTask(
                    prediction_id=None,
                    node_type=node_type,
                    node_id=str(node_id),
                    predict_time=detect_time or now,
                    predict_status='正常',
                    status_code=0,  # 模型当时的预测等级（漏报时模型预测为正常）
                    confidence=1.0,
                    risk_score=float(actual_status_code),
                    diagnosis=description or '人工补录漏报：模型未预测到但现场发现异常',
                    recommendation='请安排现场检查并记录实际情况',
                    model_version_id=model_version_id,
                    review_status='confirmed_anomaly',
                    reviewer=reporter,
                    review_time=now,
                    conclusion=description or '现场确认存在模型未预测到的异常',
                    ground_truth_label='missed',
                    is_high_value=True,
                    diagnostic_report_id=diagnostic_report_id,
                    created_at=now,
                    updated_at=now,
                )
                db.add(task)
                db.flush()
                logger.info(f"已补录漏报复核任务: id={task.id} {node_type}/{node_id}")
                return self._to_dict(task)
        except Exception as e:
            logger.error(f"补录漏报失败: {e}")
            return None

    # ==================== 状态流转 ====================

    def transition(
        self,
        task_id: int,
        to_status: str,
        reviewer: Optional[str] = None,
        site_note: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        将复核任务流转到下一个状态。
        """
        if to_status not in self.STATUS_LABELS:
            raise ValueError(f"非法状态: {to_status}")
        with get_db() as db:
            if db is None:
                return None
            task = db.query(ReviewTask).filter(ReviewTask.id == task_id).first()
            if task is None:
                return None
            allowed = self.allowed_transitions.get(task.review_status, [])
            if to_status not in allowed:
                raise ValueError(
                    f"不允许从 {task.review_status} 流转到 {to_status}，"
                    f"允许: {allowed}"
                )
            task.review_status = to_status
            task.updated_at = datetime.now()
            if reviewer:
                task.reviewer = reviewer
            if task.review_time is None:
                task.review_time = datetime.now()
            if site_note:
                task.site_note = site_note[:1900]
            if to_status == 'accepted':
                task.review_time = datetime.now()
            if to_status == 'closed':
                task.closed_at = datetime.now()
            db.flush()
            return self._to_dict(task)

    def accept(self, task_id: int, reviewer: str) -> Optional[Dict[str, Any]]:
        return self.transition(task_id, 'accepted', reviewer=reviewer)

    def start_checking(self, task_id: int) -> Optional[Dict[str, Any]]:
        return self.transition(task_id, 'checking')

    # ==================== 提交结论 ====================

    def submit_conclusion(
        self,
        task_id: int,
        ground_truth_label: str,
        conclusion: str,
        reviewer: Optional[str] = None,
        site_note: Optional[str] = None,
        is_high_value: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        提交复核结论，写入回流标签。
        ground_truth_label: true_anomaly / false_alarm / missed / severe / normal
        """
        valid_labels = {'true_anomaly', 'false_alarm', 'missed', 'severe', 'normal'}
        if ground_truth_label not in valid_labels:
            raise ValueError(f"非法标签: {ground_truth_label}")

        with get_db() as db:
            if db is None:
                return None
            task = db.query(ReviewTask).filter(ReviewTask.id == task_id).first()
            if task is None:
                return None

            task.ground_truth_label = ground_truth_label
            task.conclusion = conclusion[:900]
            task.updated_at = datetime.now()
            if reviewer:
                task.reviewer = reviewer
            if site_note:
                task.site_note = site_note[:1900]

            # 根据标签自动流转
            if ground_truth_label == 'false_alarm':
                task.review_status = 'confirmed_false'
            elif ground_truth_label in ('true_anomaly', 'severe'):
                task.review_status = 'confirmed_anomaly'
            elif ground_truth_label == 'normal':
                task.review_status = 'confirmed_false'
            elif ground_truth_label == 'missed':
                task.review_status = 'confirmed_anomaly'

            # 判定高价值难例
            if is_high_value is None:
                task.is_high_value = self._judge_high_value(task, ground_truth_label)
            else:
                task.is_high_value = is_high_value

            db.flush()
            return self._to_dict(task)

    def mark_repair_done(self, task_id: int, note: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with get_db() as db:
            if db is None:
                return None
            task = db.query(ReviewTask).filter(ReviewTask.id == task_id).first()
            if task is None:
                return None
            task.review_status = 'repair_done'
            if note:
                task.site_note = ((task.site_note or '') + ' | ' + note)[:1900]
            task.updated_at = datetime.now()
            db.flush()
            return self._to_dict(task)

    def close(self, task_id: int) -> Optional[Dict[str, Any]]:
        return self.transition(task_id, 'closed')

    def _judge_high_value(self, task: ReviewTask, label: str) -> bool:
        rules = self.high_value_rules
        # 高等级误报（预测紧急/故障但实际为误报）
        if label == 'false_alarm' and task.status_code in rules.get(
                'false_alarm_high_status', [3, 4]):
            return True
        # 漏报：预测为正常/关注但后验为异常
        if label == 'missed' and rules.get('missed_detection', True):
            return True
        # 现场确认实际比预测更严重（无论原始预测等级）
        if label == 'severe':
            return True
        # 预测等级与后验严重不符
        if rules.get('severity_mismatch', True):
            label_code_map = {'normal': 0, 'false_alarm': 0,
                              'true_anomaly': task.status_code or 2,
                              'missed': 4, 'severe': 4}
            actual_code = label_code_map.get(label)
            if actual_code is not None and task.status_code is not None:
                if abs(actual_code - task.status_code) >= 2:
                    return True
        return False

    # ==================== 查询 ====================

    def get(self, task_id: int) -> Optional[Dict[str, Any]]:
        with get_db() as db:
            if db is None:
                return None
            task = db.query(ReviewTask).filter(ReviewTask.id == task_id).first()
            return self._to_dict(task) if task else None

    def find_by_diagnostic_report(self, diagnostic_report_id: int) -> Optional[Dict[str, Any]]:
        """通过诊断报告ID反查关联的复核任务"""
        with get_db() as db:
            if db is None:
                return None
            task = db.query(ReviewTask).filter(
                ReviewTask.diagnostic_report_id == diagnostic_report_id
            ).first()
            return self._to_dict(task) if task else None

    def list_tasks(
        self,
        node_type: Optional[str] = None,
        node_id: Optional[str] = None,
        review_status: Optional[str] = None,
        ground_truth_label: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        with get_db() as db:
            if db is None:
                return []
            query = db.query(ReviewTask)
            if node_type:
                query = query.filter(ReviewTask.node_type == node_type)
            if node_id:
                query = query.filter(ReviewTask.node_id == str(node_id))
            if review_status:
                query = query.filter(ReviewTask.review_status == review_status)
            if ground_truth_label:
                query = query.filter(ReviewTask.ground_truth_label == ground_truth_label)
            rows = (query.order_by(ReviewTask.id.desc())
                    .offset(offset).limit(limit).all())
            return [self._to_dict(r) for r in rows]

    def list_samples(
        self,
        sample_type: str = 'false_alarm',
        limit: int = 100,
        node_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        筛出用于模型分析的样本。
        sample_type: false_alarm / missed / high_value / true_anomaly
        """
        with get_db() as db:
            if db is None:
                return []
            query = db.query(ReviewTask)
            if sample_type == 'false_alarm':
                query = query.filter(ReviewTask.ground_truth_label == 'false_alarm')
            elif sample_type == 'missed':
                query = query.filter(ReviewTask.ground_truth_label == 'missed')
            elif sample_type == 'true_anomaly':
                query = query.filter(
                    ReviewTask.ground_truth_label.in_(['true_anomaly', 'severe']))
            elif sample_type == 'high_value':
                query = query.filter(ReviewTask.is_high_value.is_(True))
            else:
                raise ValueError(f"未知样本类型: {sample_type}")
            if node_type:
                query = query.filter(ReviewTask.node_type == node_type)
            rows = (query.order_by(ReviewTask.id.desc()).limit(limit).all())
            return [self._to_dict(r) for r in rows]

    def stats(self) -> Dict[str, Any]:
        """复核任务统计概览"""
        with get_db() as db:
            if db is None:
                return {'total': 0, 'by_status': {}, 'by_label': {}}
            total = db.query(ReviewTask).count()
            by_status: Dict[str, int] = {}
            by_label: Dict[str, int] = {}
            for s in self.STATUS_LABELS:
                by_status[s] = db.query(ReviewTask).filter(
                    ReviewTask.review_status == s).count()
            for label in ['true_anomaly', 'false_alarm', 'missed', 'severe', 'normal', None]:
                cnt = db.query(ReviewTask).filter(
                    ReviewTask.ground_truth_label == label).count()
                if label is not None:
                    by_label[label] = cnt
            return {
                'total': total,
                'by_status': by_status,
                'by_label': by_label,
                'high_value_count': db.query(ReviewTask).filter(
                    ReviewTask.is_high_value.is_(True)).count(),
            }

    # ==================== 辅助 ====================

    @staticmethod
    def _to_dict(task: ReviewTask) -> Dict[str, Any]:
        return {
            'id': task.id,
            'prediction_id': task.prediction_id,
            'node_type': task.node_type,
            'node_id': task.node_id,
            'predict_time': task.predict_time.isoformat() if task.predict_time else None,
            'predict_status': task.predict_status,
            'status_code': task.status_code,
            'confidence': float(task.confidence) if task.confidence is not None else None,
            'risk_score': float(task.risk_score) if task.risk_score is not None else None,
            'diagnosis': task.diagnosis,
            'recommendation': task.recommendation,
            'model_version_id': task.model_version_id,
            'review_status': task.review_status,
            'review_status_label': ReviewService.STATUS_LABELS.get(task.review_status, task.review_status),
            'reviewer': task.reviewer,
            'review_time': task.review_time.isoformat() if task.review_time else None,
            'conclusion': task.conclusion,
            'site_note': task.site_note,
            'ground_truth_label': task.ground_truth_label,
            'is_high_value': task.is_high_value or False,
            'diagnostic_report_id': task.diagnostic_report_id,
            'created_at': task.created_at.isoformat() if task.created_at else None,
            'updated_at': task.updated_at.isoformat() if task.updated_at else None,
            'closed_at': task.closed_at.isoformat() if task.closed_at else None,
        }


review_service = ReviewService()
