"""
告警复核闭环服务模块

管理高等级预警的复核任务全流程，支持状态流转和数据回流。

主要功能:
1. 高等级预警自动创建复核任务
2. 复核任务状态流转（待复核->已受理->现场检查->结论->关闭）
3. 复核结论记录（真异常/误报/漏报/严重问题）
4. 数据回流，为模型迭代提供标注样本
5. 误报/漏报/难例样本筛选

使用示例:
    from app.services.review_service import ReviewService

    service = ReviewService()
    task = service.create_review_task(...)
"""

import json
from datetime import datetime
from typing import Dict, List, Optional, Any
from loguru import logger

from app.utils.config import config
from app.utils.database import get_db, ReviewTask, PredictionRecord


class ReviewService:
    """
    告警复核闭环服务类

    管理复核任务的创建、流转、结论记录和数据回流。
    """

    STATUS_TRANSITIONS = {
        'pending': ['accepted', 'closed'],
        'accepted': ['on_site_inspection', 'closed'],
        'on_site_inspection': ['confirmed_anomaly', 'confirmed_false_positive', 'closed'],
        'confirmed_anomaly': ['maintenance_completed', 'closed'],
        'confirmed_false_positive': ['closed'],
        'maintenance_completed': ['closed'],
        'closed': []
    }

    HIGH_LEVEL_STATUSES = {2: '检查级预警', 3: '紧急级预警', 4: '故障'}

    def __init__(self):
        self.config = config.get('review_workflow', {})
        self.auto_threshold = self.config.get('auto_create_threshold', 2)
        logger.info("告警复核闭环服务初始化完成")

    def create_review_task(
        self,
        node_type: str,
        node_id: str,
        prediction_id: Optional[int] = None,
        prediction_time: Optional[datetime] = None,
        predicted_status: str = '',
        predicted_status_code: int = 0,
        confidence: float = 0.0,
        risk_score: float = 0.0,
        diagnosis_summary: str = '',
        suggested_action: str = '',
        model_version: str = ''
    ) -> Dict[str, Any]:
        """
        创建复核任务

        Args:
            node_type: 节点类型
            node_id: 节点ID
            prediction_id: 关联预测记录ID
            prediction_time: 预测时间
            predicted_status: 预测状态
            predicted_status_code: 预测状态码
            confidence: 置信度
            risk_score: 风险分数
            diagnosis_summary: 诊断摘要
            suggested_action: 建议动作
            model_version: 模型版本

        Returns:
            Dict: 创建结果
        """
        if predicted_status_code < self.auto_threshold:
            return {'status': 'skipped', 'reason': '预警等级未达阈值'}

        try:
            task_no = self._generate_task_no()

            task = ReviewTask(
                task_no=task_no,
                node_type=node_type,
                node_id=node_id,
                prediction_id=prediction_id,
                prediction_time=prediction_time or datetime.now(),
                predicted_status=predicted_status,
                predicted_status_code=predicted_status_code,
                confidence=confidence,
                risk_score=risk_score,
                diagnosis_summary=diagnosis_summary,
                suggested_action=suggested_action,
                model_version=model_version,
                status='pending'
            )

            with get_db() as db:
                if db is None:
                    logger.warning("数据库不可用，复核任务创建跳过")
                    return {'status': 'skipped', 'task_no': task_no}

                db.add(task)
                db.flush()

                if prediction_id:
                    record = db.query(PredictionRecord).filter(
                        PredictionRecord.id == prediction_id
                    ).first()
                    if record:
                        record.review_task_id = task.id

                db.commit()

                logger.info(f"复核任务创建: {task_no}, {node_type}/{node_id}, 状态={predicted_status}")
                return {
                    'status': 'success',
                    'task_id': task.id,
                    'task_no': task_no,
                    'task_status': task.status
                }

        except Exception as e:
            logger.error(f"创建复核任务失败: {e}")
            return {'status': 'failed', 'error': str(e)}

    def get_task(self, task_id: int) -> Optional[Dict[str, Any]]:
        """获取复核任务详情"""
        try:
            with get_db() as db:
                if db is None:
                    return None
                task = db.query(ReviewTask).filter(ReviewTask.id == task_id).first()
                return self._task_to_dict(task) if task else None
        except Exception as e:
            logger.error(f"获取任务失败: {e}")
            return None

    def get_task_by_no(self, task_no: str) -> Optional[Dict[str, Any]]:
        """根据任务编号获取详情"""
        try:
            with get_db() as db:
                if db is None:
                    return None
                task = db.query(ReviewTask).filter(ReviewTask.task_no == task_no).first()
                return self._task_to_dict(task) if task else None
        except Exception as e:
            logger.error(f"获取任务失败: {e}")
            return None

    def list_tasks(
        self,
        node_type: Optional[str] = None,
        node_id: Optional[str] = None,
        status: Optional[str] = None,
        assignee: Optional[str] = None,
        conclusion: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: int = 100,
        offset: int = 0
    ) -> Dict[str, Any]:
        """
        查询复核任务列表

        Returns:
            Dict: 包含tasks列表和total总数
        """
        try:
            with get_db() as db:
                if db is None:
                    return {'tasks': [], 'total': 0}

                query = db.query(ReviewTask)

                if node_type:
                    query = query.filter(ReviewTask.node_type == node_type)
                if node_id:
                    query = query.filter(ReviewTask.node_id == node_id)
                if status:
                    query = query.filter(ReviewTask.status == status)
                if assignee:
                    query = query.filter(ReviewTask.assignee == assignee)
                if conclusion:
                    query = query.filter(ReviewTask.review_conclusion == conclusion)
                if start_date:
                    query = query.filter(ReviewTask.prediction_time >= start_date)
                if end_date:
                    query = query.filter(ReviewTask.prediction_time <= end_date)

                total = query.count()
                tasks = query.order_by(ReviewTask.created_at.desc()).offset(offset).limit(limit).all()

                return {
                    'tasks': [self._task_to_dict(t) for t in tasks],
                    'total': total
                }
        except Exception as e:
            logger.error(f"查询任务列表失败: {e}")
            return {'tasks': [], 'total': 0}

    def accept_task(self, task_id: int, assignee: str) -> Dict[str, Any]:
        """
        受理复核任务

        Args:
            task_id: 任务ID
            assignee: 受理人

        Returns:
            Dict: 操作结果
        """
        return self._transition_status(task_id, 'accepted', assignee=assignee)

    def start_inspection(self, task_id: int) -> Dict[str, Any]:
        """开始现场检查"""
        return self._transition_status(task_id, 'on_site_inspection')

    def submit_review(
        self,
        task_id: int,
        conclusion: str,
        on_site_note: str = '',
        is_maintenance_completed: bool = False,
        feedback_text: str = ''
    ) -> Dict[str, Any]:
        """
        提交复核结论

        Args:
            task_id: 任务ID
            conclusion: 复核结论 (true_anomaly/false_positive/missed/severe)
            on_site_note: 现场备注
            is_maintenance_completed: 是否已完成维修
            feedback_text: 反馈文本

        Returns:
            Dict: 操作结果
        """
        valid_conclusions = ['true_anomaly', 'false_positive', 'missed', 'severe']
        if conclusion not in valid_conclusions:
            return {'status': 'failed', 'error': f'无效结论: {conclusion}'}

        try:
            with get_db() as db:
                if db is None:
                    return {'status': 'failed', 'error': '数据库不可用'}

                task = db.query(ReviewTask).filter(ReviewTask.id == task_id).first()
                if not task:
                    return {'status': 'failed', 'error': '任务不存在'}

                if conclusion == 'true_anomaly' or conclusion == 'severe':
                    task.status = 'confirmed_anomaly'
                elif conclusion == 'false_positive':
                    task.status = 'confirmed_false_positive'
                else:
                    task.status = 'closed'

                task.review_conclusion = conclusion
                task.on_site_note = on_site_note
                task.reviewed_at = datetime.now()
                task.feedback_text = feedback_text

                label_mapping = self.config.get('data_feedback', {}).get('label_mapping', {})
                task.data_label = label_mapping.get(conclusion, conclusion)

                if is_maintenance_completed:
                    task.maintenance_completed = True
                    task.status = 'maintenance_completed'
                    task.completed_at = datetime.now()

                db.commit()

                logger.info(f"复核结论提交: {task.task_no}, conclusion={conclusion}")
                return {
                    'status': 'success',
                    'task_status': task.status,
                    'conclusion': conclusion,
                    'data_label': task.data_label
                }

        except Exception as e:
            logger.error(f"提交复核结论失败: {e}")
            return {'status': 'failed', 'error': str(e)}

    def complete_maintenance(self, task_id: int, note: str = '') -> Dict[str, Any]:
        """标记维修完成"""
        try:
            with get_db() as db:
                if db is None:
                    return {'status': 'failed', 'error': '数据库不可用'}

                task = db.query(ReviewTask).filter(ReviewTask.id == task_id).first()
                if not task:
                    return {'status': 'failed', 'error': '任务不存在'}

                task.status = 'maintenance_completed'
                task.maintenance_completed = True
                task.completed_at = datetime.now()
                if note:
                    task.on_site_note = (task.on_site_note or '') + f"\n维修完成: {note}"

                db.commit()
                return {'status': 'success', 'task_status': task.status}

        except Exception as e:
            logger.error(f"标记维修完成失败: {e}")
            return {'status': 'failed', 'error': str(e)}

    def close_task(self, task_id: int) -> Dict[str, Any]:
        """关闭复核任务"""
        return self._transition_status(task_id, 'closed')

    def create_missed_anomaly_task(
        self,
        node_type: str,
        node_id: str,
        found_at: Optional[datetime] = None,
        found_by: str = '',
        note: str = '',
        actual_severity: str = 'true_anomaly'
    ) -> Dict[str, Any]:
        """
        创建漏报任务（事后发现异常但模型未报警）

        用于现场发现模型未预测到的异常时人工补录，产生的样本会作为漏报回流。

        Args:
            node_type: 节点类型
            node_id: 节点ID
            found_at: 发现时间
            found_by: 发现人
            note: 现场备注
            actual_severity: 实际严重程度 (true_anomaly/severe)

        Returns:
            Dict: 创建结果
        """
        try:
            task_no = self._generate_task_no()

            task = ReviewTask(
                task_no=task_no,
                node_type=node_type,
                node_id=node_id,
                prediction_time=found_at or datetime.now(),
                predicted_status='正常',
                predicted_status_code=0,
                confidence=1.0,
                risk_score=0.0,
                diagnosis_summary='事后发现异常（模型漏报）',
                suggested_action='补录漏报样本',
                status='on_site_inspection',
                assignee=found_by or 'manual',
                accepted_at=datetime.now(),
                on_site_note=note
            )

            with get_db() as db:
                if db is None:
                    return {'status': 'failed', 'error': '数据库不可用'}

                db.add(task)
                db.flush()
                db.commit()

                logger.info(f"漏报任务创建: {task_no}, {node_type}/{node_id}")
                return {
                    'status': 'success',
                    'task_id': task.id,
                    'task_no': task_no,
                    'conclusion': 'missed'
                }

        except Exception as e:
            logger.error(f"创建漏报任务失败: {e}")
            return {'status': 'failed', 'error': str(e)}

    def get_feedback_samples(
        self,
        sample_type: str = 'false_positive',
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        获取回流样本数据

        Args:
            sample_type: 样本类型:
                - false_positive: 误报样本（模型报异常实际正常）
                - true_anomaly: 真异常样本（模型报异常实际异常）
                - missed: 漏报样本（模型报正常实际异常，事后发现）
                - severe: 严重问题样本
                - hard_cases: 难例样本（高置信误报+严重问题）
            limit: 返回数量限制

        Returns:
            List[Dict]: 样本列表
        """
        try:
            with get_db() as db:
                if db is None:
                    return []

                query = db.query(ReviewTask).filter(
                    ReviewTask.status.in_(['confirmed_false_positive', 'confirmed_anomaly', 'maintenance_completed', 'closed'])
                )

                if sample_type == 'false_positive':
                    query = query.filter(ReviewTask.review_conclusion == 'false_positive')
                elif sample_type == 'true_anomaly':
                    query = query.filter(ReviewTask.review_conclusion.in_(['true_anomaly', 'severe']))
                elif sample_type == 'missed':
                    query = query.filter(ReviewTask.review_conclusion == 'missed')
                elif sample_type == 'severe':
                    query = query.filter(ReviewTask.review_conclusion == 'severe')
                elif sample_type == 'hard_cases':
                    query = query.filter(
                        ((ReviewTask.review_conclusion == 'false_positive') & (ReviewTask.confidence > 0.9)) |
                        (ReviewTask.review_conclusion == 'severe') |
                        (ReviewTask.review_conclusion == 'missed')
                    )

                tasks = query.order_by(ReviewTask.reviewed_at.desc()).limit(limit).all()

                samples = []
                for t in tasks:
                    samples.append({
                        'task_no': t.task_no,
                        'node_type': t.node_type,
                        'node_id': t.node_id,
                        'predicted_status': t.predicted_status,
                        'predicted_status_code': t.predicted_status_code,
                        'confidence': t.confidence,
                        'risk_score': t.risk_score,
                        'conclusion': t.review_conclusion,
                        'data_label': t.data_label,
                        'on_site_note': t.on_site_note,
                        'prediction_time': t.prediction_time.isoformat() if t.prediction_time else None,
                        'reviewed_at': t.reviewed_at.isoformat() if t.reviewed_at else None
                    })

                return samples

        except Exception as e:
            logger.error(f"获取回流样本失败: {e}")
            return []

    def get_review_stats(self, days: int = 30) -> Dict[str, Any]:
        """获取复核统计数据"""
        try:
            with get_db() as db:
                if db is None:
                    return {}

                from datetime import timedelta
                since = datetime.now() - timedelta(days=days)

                tasks = db.query(ReviewTask).filter(
                    ReviewTask.created_at >= since
                ).all()

                total = len(tasks)
                by_status = {}
                by_conclusion = {}

                for t in tasks:
                    by_status[t.status] = by_status.get(t.status, 0) + 1
                    if t.review_conclusion:
                        by_conclusion[t.review_conclusion] = by_conclusion.get(t.review_conclusion, 0) + 1

                closed = by_conclusion.get('true_anomaly', 0) + by_conclusion.get('severe', 0) + by_conclusion.get('false_positive', 0)
                false_positives = by_conclusion.get('false_positive', 0)
                precision = closed / (closed + false_positives) if (closed + false_positives) > 0 else None

                return {
                    'period_days': days,
                    'total_tasks': total,
                    'by_status': by_status,
                    'by_conclusion': by_conclusion,
                    'false_positive_rate': false_positives / closed if closed > 0 else None,
                    'estimated_precision': precision
                }

        except Exception as e:
            logger.error(f"获取复核统计失败: {e}")
            return {}

    def should_create_review(self, status_code: int) -> bool:
        """判断是否需要创建复核任务"""
        return status_code >= self.auto_threshold

    def _transition_status(
        self,
        task_id: int,
        target_status: str,
        assignee: str = None
    ) -> Dict[str, Any]:
        """状态流转内部方法"""
        try:
            with get_db() as db:
                if db is None:
                    return {'status': 'failed', 'error': '数据库不可用'}

                task = db.query(ReviewTask).filter(ReviewTask.id == task_id).first()
                if not task:
                    return {'status': 'failed', 'error': '任务不存在'}

                allowed = self.STATUS_TRANSITIONS.get(task.status, [])
                if target_status not in allowed and target_status != task.status:
                    return {
                        'status': 'failed',
                        'error': f'不允许从 {task.status} 流转到 {target_status}',
                        'allowed_transitions': allowed
                    }

                task.status = target_status

                if target_status == 'accepted':
                    task.assignee = assignee
                    task.accepted_at = datetime.now()
                elif target_status == 'closed':
                    task.completed_at = datetime.now()

                db.commit()

                return {
                    'status': 'success',
                    'task_no': task.task_no,
                    'previous_status': task.status,
                    'new_status': target_status
                }

        except Exception as e:
            logger.error(f"状态流转失败: {e}")
            return {'status': 'failed', 'error': str(e)}

    def _generate_task_no(self) -> str:
        """生成任务编号"""
        import random
        ts = datetime.now().strftime('%Y%m%d%H%M%S')
        rand = random.randint(100, 999)
        return f"RV{ts}{rand}"

    def _task_to_dict(self, task: ReviewTask) -> Dict[str, Any]:
        """ORM对象转字典"""
        return {
            'id': task.id,
            'task_no': task.task_no,
            'node_type': task.node_type,
            'node_id': task.node_id,
            'prediction_id': task.prediction_id,
            'prediction_time': task.prediction_time.isoformat() if task.prediction_time else None,
            'predicted_status': task.predicted_status,
            'predicted_status_code': task.predicted_status_code,
            'confidence': task.confidence,
            'risk_score': task.risk_score,
            'diagnosis_summary': task.diagnosis_summary,
            'suggested_action': task.suggested_action,
            'model_version': task.model_version,
            'status': task.status,
            'assignee': task.assignee,
            'accepted_at': task.accepted_at.isoformat() if task.accepted_at else None,
            'reviewed_at': task.reviewed_at.isoformat() if task.reviewed_at else None,
            'review_conclusion': task.review_conclusion,
            'on_site_note': task.on_site_note,
            'maintenance_completed': task.maintenance_completed,
            'completed_at': task.completed_at.isoformat() if task.completed_at else None,
            'data_label': task.data_label,
            'feedback_text': task.feedback_text,
            'created_at': task.created_at.isoformat() if task.created_at else None,
            'updated_at': task.updated_at.isoformat() if task.updated_at else None
        }
