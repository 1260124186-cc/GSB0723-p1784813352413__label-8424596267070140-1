"""
预测追踪查询服务

提供历史预测记录的查询能力，关联模型版本、复核任务、诊断报告、漂移记录等信息。
支持运维和算法组事后追溯：某次预测用了哪个模型、有没有触发漂移、复核结论如何。
"""
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from loguru import logger

from app.utils.database import get_db, PredictionRecord, ReviewTask, DiagnosticReport, DriftMonitor, RetrainingTask, ModelRegistry


class PredictionTraceService:
    """预测追踪服务"""

    def get_prediction_record(self, record_id: int) -> Optional[Dict[str, Any]]:
        """
        获取单次预测记录详情，包含关联信息

        Returns:
            Dict with:
            - prediction: 预测基本信息（状态、置信度、风险分、模型版本）
            - model_version: 对应的模型版本详情
            - review_task: 关联的复核任务（如有）
            - diagnostic_report: 关联的诊断报告（如有）
        """
        try:
            with get_db() as db:
                if db is None:
                    return None

                record = db.query(PredictionRecord).filter(PredictionRecord.id == record_id).first()
                if not record:
                    return None

                result = self._format_prediction_record(record)

                # 关联模型版本
                if record.model_version_id:
                    model = db.query(ModelRegistry).filter(
                        ModelRegistry.id == record.model_version_id
                    ).first()
                    if model:
                        result['model_version_detail'] = {
                            'version': model.version,
                            'status': model.status,
                            'metrics': json.loads(model.metrics) if model.metrics else None,
                            'trained_at': model.trained_at.isoformat() if model.trained_at else None,
                            'sample_count': model.sample_count,
                            'file_path': model.file_path
                        }

                # 关联复核任务
                review = db.query(ReviewTask).filter(
                    ReviewTask.prediction_id == record_id
                ).first()
                if review:
                    result['review_task'] = {
                        'task_no': review.task_no,
                        'status': review.status,
                        'assignee': review.assignee,
                        'review_conclusion': review.review_conclusion,
                        'data_label': review.data_label,
                        'on_site_note': review.on_site_note,
                        'created_at': review.created_at.isoformat() if review.created_at else None,
                        'reviewed_at': review.reviewed_at.isoformat() if review.reviewed_at else None
                    }
                elif record.review_task_id:
                    review = db.query(ReviewTask).filter(
                        ReviewTask.id == record.review_task_id
                    ).first()
                    if review:
                        result['review_task'] = {
                            'task_no': review.task_no,
                            'status': review.status,
                            'assignee': review.assignee,
                            'review_conclusion': review.review_conclusion,
                            'data_label': review.data_label,
                            'on_site_note': review.on_site_note
                        }

                # 关联诊断报告（通过prediction_id或相近时间）
                report = db.query(DiagnosticReport).filter(
                    DiagnosticReport.prediction_id == record_id
                ).first()
                if not report:
                    report = db.query(DiagnosticReport).filter(
                        DiagnosticReport.node_type == record.node_type,
                        DiagnosticReport.node_id == record.node_id,
                        DiagnosticReport.generated_at >= record.prediction_time - timedelta(seconds=5),
                        DiagnosticReport.generated_at <= record.prediction_time + timedelta(seconds=10)
                    ).first()

                if report:
                    result['diagnostic_report'] = {
                        'id': report.id,
                        'status': report.report_type,
                        'text_summary': report.text_summary,
                        'generated_at': report.generated_at.isoformat() if report.generated_at else None,
                        'evidence_points': json.loads(report.evidence_points) if report.evidence_points else None
                    }

                return result

        except Exception as e:
            logger.error(f"查询预测记录失败: {e}")
            return None

    def list_prediction_records(
        self,
        node_type: Optional[str] = None,
        node_id: Optional[str] = None,
        status_code: Optional[int] = None,
        model_version: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100,
        offset: int = 0
    ) -> Dict[str, Any]:
        """
        查询历史预测记录列表，支持多条件筛选
        """
        try:
            with get_db() as db:
                if db is None:
                    return {'records': [], 'total': 0}

                query = db.query(PredictionRecord)

                if node_type:
                    query = query.filter(PredictionRecord.node_type == node_type)
                if node_id:
                    query = query.filter(PredictionRecord.node_id == node_id)
                if status_code is not None:
                    query = query.filter(PredictionRecord.status_code == status_code)
                if model_version:
                    query = query.filter(PredictionRecord.model_version == model_version)
                if start_time:
                    query = query.filter(PredictionRecord.prediction_time >= start_time)
                if end_time:
                    query = query.filter(PredictionRecord.prediction_time <= end_time)

                total = query.count()
                records = query.order_by(
                    PredictionRecord.prediction_time.desc()
                ).offset(offset).limit(limit).all()

                return {
                    'records': [self._format_prediction_record(r) for r in records],
                    'total': total
                }

        except Exception as e:
            logger.error(f"查询预测记录列表失败: {e}")
            return {'records': [], 'total': 0}

    def list_retraining_tasks(
        self,
        status: Optional[str] = None,
        model_type: Optional[str] = None,
        node_id: Optional[str] = None,
        trigger_reason: Optional[str] = None,
        limit: int = 100,
        offset: int = 0
    ) -> Dict[str, Any]:
        """
        查询待重训任务列表

        Args:
            status: pending/running/completed/failed
            model_type: bolt/flange
            trigger_reason: drift/manual/scheduled
        """
        try:
            with get_db() as db:
                if db is None:
                    return {'tasks': [], 'total': 0}

                query = db.query(RetrainingTask)

                if status:
                    query = query.filter(RetrainingTask.status == status)
                if model_type:
                    query = query.filter(RetrainingTask.model_type == model_type)
                if node_id:
                    query = query.filter(RetrainingTask.node_id == node_id)
                if trigger_reason:
                    query = query.filter(RetrainingTask.trigger_reason == trigger_reason)

                total = query.count()
                tasks = query.order_by(RetrainingTask.created_at.desc()).offset(offset).limit(limit).all()

                return {
                    'tasks': [self._format_retraining_task(t) for t in tasks],
                    'total': total
                }

        except Exception as e:
            logger.error(f"查询重训任务失败: {e}")
            return {'tasks': [], 'total': 0}

    def update_retraining_task(
        self,
        task_id: int,
        status: str,
        new_model_version: Optional[str] = None,
        error_message: Optional[str] = None,
        result_metrics: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        更新重训任务状态

        Args:
            task_id: 任务ID
            status: pending/running/completed/failed
            new_model_version: 训练完成后的新版本号
            result_metrics: 训练结果指标
        """
        try:
            with get_db() as db:
                if db is None:
                    return {'status': 'failed', 'error': '数据库不可用'}

                task = db.query(RetrainingTask).filter(RetrainingTask.id == task_id).first()
                if not task:
                    return {'status': 'failed', 'error': '任务不存在'}

                task.status = status
                if status == 'running':
                    task.started_at = datetime.now()
                elif status in ('completed', 'failed'):
                    task.completed_at = datetime.now()

                if new_model_version:
                    task.new_model_version = new_model_version
                if error_message:
                    task.error_message = error_message
                if result_metrics:
                    task.result_metrics = json.dumps(result_metrics, ensure_ascii=False)

                db.commit()
                return {'status': 'success', 'task_id': task_id, 'task_status': status}

        except Exception as e:
            logger.error(f"更新重训任务失败: {e}")
            return {'status': 'failed', 'error': str(e)}

    def get_node_full_trace(
        self,
        node_type: str,
        node_id: str,
        days: int = 7
    ) -> Dict[str, Any]:
        """
        获取指定节点的完整追踪视图：
        - 近期预测记录
        - 漂移检测历史
        - 复核任务
        - 重训任务
        - 模型版本历史
        """
        try:
            since = datetime.now() - timedelta(days=days)

            with get_db() as db:
                if db is None:
                    return {}

                # 预测记录
                predictions = db.query(PredictionRecord).filter(
                    PredictionRecord.node_type == node_type,
                    PredictionRecord.node_id == node_id,
                    PredictionRecord.prediction_time >= since
                ).order_by(PredictionRecord.prediction_time.desc()).limit(50).all()

                # 漂移记录
                drifts = db.query(DriftMonitor).filter(
                    DriftMonitor.node_type == node_type,
                    DriftMonitor.node_id == node_id,
                    DriftMonitor.stats_time >= since
                ).order_by(DriftMonitor.stats_time.desc()).limit(20).all()

                # 复核任务
                reviews = db.query(ReviewTask).filter(
                    ReviewTask.node_type == node_type,
                    ReviewTask.node_id == node_id,
                    ReviewTask.created_at >= since
                ).order_by(ReviewTask.created_at.desc()).limit(20).all()

                # 重训任务
                retrainings = db.query(RetrainingTask).filter(
                    RetrainingTask.model_type == node_type,
                    RetrainingTask.node_id == node_id,
                    RetrainingTask.created_at >= since
                ).order_by(RetrainingTask.created_at.desc()).all()

                # 模型版本
                models = db.query(ModelRegistry).filter(
                    ModelRegistry.model_type == node_type,
                    ModelRegistry.node_id == node_id
                ).order_by(ModelRegistry.trained_at.desc()).limit(10).all()

                return {
                    'node_type': node_type,
                    'node_id': node_id,
                    'period_days': days,
                    'summary': {
                        'prediction_count': len(predictions),
                        'drift_count': len(drifts),
                        'review_count': len(reviews),
                        'retraining_count': len(retrainings),
                        'model_version_count': len(models),
                        'latest_drift_level': drifts[0].drift_level if drifts else None,
                        'latest_model_version': models[0].version if models else None
                    },
                    'recent_predictions': [self._format_prediction_record(p) for p in predictions[:10]],
                    'drift_history': [{
                        'time': d.stats_time.isoformat() if d.stats_time else None,
                        'window_days': d.window_days,
                        'drift_level': d.drift_level,
                        'drift_score': float(d.drift_score) if d.drift_score else 0,
                        'baseline_version': d.baseline_version,
                        'triggered_retrain': bool(d.triggered_retrain),
                        'details': json.loads(d.drift_details) if d.drift_details else None
                    } for d in drifts],
                    'reviews': [{
                        'task_no': r.task_no,
                        'status': r.status,
                        'predicted_status': r.predicted_status,
                        'conclusion': r.review_conclusion,
                        'data_label': r.data_label,
                        'assignee': r.assignee,
                        'created_at': r.created_at.isoformat() if r.created_at else None
                    } for r in reviews],
                    'retraining_tasks': [self._format_retraining_task(t) for t in retrainings],
                    'model_versions': [{
                        'version': m.version,
                        'status': m.status,
                        'is_current': bool(m.is_current),
                        'trained_at': m.trained_at.isoformat() if m.trained_at else None,
                        'val_acc': json.loads(m.metrics).get('val_acc') if m.metrics else None,
                        'sample_count': m.sample_count
                    } for m in models]
                }

        except Exception as e:
            logger.error(f"获取节点追踪失败: {e}")
            return {}

    def _format_prediction_record(self, r: PredictionRecord) -> Dict[str, Any]:
        """格式化预测记录"""
        input_summary = {}
        prediction_detail = {}
        if r.input_data_summary:
            try:
                input_summary = json.loads(r.input_data_summary)
            except Exception:
                pass
        if r.prediction_detail:
            try:
                prediction_detail = json.loads(r.prediction_detail)
            except Exception:
                pass

        return {
            'id': r.id,
            'node_type': r.node_type,
            'node_id': r.node_id,
            'prediction_time': r.prediction_time.isoformat() if r.prediction_time else None,
            'model_version': r.model_version,
            'model_version_id': r.model_version_id,
            'status': r.status,
            'status_code': r.status_code,
            'confidence': float(r.confidence) if r.confidence else None,
            'risk_score': float(r.risk_score) if r.risk_score else None,
            'input_summary': input_summary,
            'risk_level': prediction_detail.get('risk_level'),
            'diagnosis': prediction_detail.get('diagnosis'),
            'review_task_id': r.review_task_id
        }

    def _format_retraining_task(self, t: RetrainingTask) -> Dict[str, Any]:
        """格式化重训任务"""
        return {
            'id': t.id,
            'task_no': t.task_no,
            'model_type': t.model_type,
            'node_id': t.node_id,
            'trigger_reason': t.trigger_reason,
            'status': t.status,
            'priority': t.priority,
            'assigned_to': t.assigned_to,
            'new_model_version': t.new_model_version,
            'drift_report_id': t.drift_report_id,
            'created_at': t.created_at.isoformat() if t.created_at else None,
            'started_at': t.started_at.isoformat() if t.started_at else None,
            'completed_at': t.completed_at.isoformat() if t.completed_at else None,
            'result_metrics': json.loads(t.result_metrics) if t.result_metrics else None,
            'error_message': t.error_message
        }
