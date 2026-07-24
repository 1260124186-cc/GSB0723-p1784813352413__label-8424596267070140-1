"""
API路由定义

定义所有REST API端点和处理逻辑。

端点:
- GET /health: 健康检查
- POST /predict/bolt: 螺栓状态预测
- POST /predict/flange: 法兰面状态预测
- POST /risk/assess: 风险评估
- POST /forecast/monthly: 月度预测
- POST /model/train: 模型训练
- GET /model/info: 模型信息
- POST /strategy/config: 策略配置
"""

import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional
from fastapi import APIRouter, HTTPException, BackgroundTasks
from loguru import logger

from app.api.schemas import (
    HealthResponse, ErrorResponse,
    BoltPredictionRequest, BoltPredictionResponse,
    FlangePredictionRequest, FlangePredictionResponse,
    RiskAssessmentRequest, RiskAssessmentResponse,
    MonthlyForecastRequest, MonthlyForecastResponse,
    TrainingRequest, TrainingResponse,
    ModelInfoResponse,
    StrategyConfigRequest, StrategyConfigResponse,
    ModelVersionResponse, ModelActivateRequest, ModelRollbackRequest,
    ModelStatusUpdateRequest, TrainingResponseEnhanced,
    DriftAnalysisRequest, DriftAnalysisResponse,
    RetrainTaskResponse, RetrainTaskUpdateRequest, RetrainTaskCreateRequest,
    ReviewTaskResponse, ReviewTransitionRequest, ReviewConclusionRequest,
    ReviewListRequest, ReviewStatsResponse, MissedReportRequest,
    DiagnosticReportResponse, DiagnosticGenerateRequest,
)
from app.services.prediction_service import PredictionService
from app.services.training_service import TrainingService
from app.services.model_registry_service import model_registry_service
from app.services.drift_service import drift_monitor_service
from app.services.review_service import review_service
from app.services.diagnostic_service import diagnostic_service
from app.utils.config import config
from app import __version__


# 创建路由器
router = APIRouter()

# 服务实例
prediction_service = None
training_service = None


def get_prediction_service() -> PredictionService:
    """获取预测服务实例"""
    global prediction_service
    if prediction_service is None:
        prediction_service = PredictionService()
    return prediction_service


def get_training_service() -> TrainingService:
    """获取训练服务实例"""
    global training_service
    if training_service is None:
        training_service = TrainingService()
    return training_service


# ==================== 健康检查 ====================

@router.get("/health", response_model=HealthResponse, tags=["系统"])
async def health_check():
    """
    健康检查接口

    返回服务状态和版本信息。
    """
    return HealthResponse(
        status="healthy",
        version=__version__,
        timestamp=datetime.now()
    )


# ==================== 螺栓预测 ====================

@router.post(
    "/predict/bolt",
    response_model=BoltPredictionResponse,
    tags=["预测"],
    summary="螺栓状态预测"
)
async def predict_bolt(request: BoltPredictionRequest):
    """
    预测单个螺栓的状态

    基于最近100条预紧力数据，预测螺栓当前状态。

    状态类别:
    - 0: 正常
    - 1: 关注级预警
    - 2: 检查级预警
    - 3: 紧急级预警
    - 4: 故障
    """
    try:
        service = get_prediction_service()

        # 获取螺栓ID（支持中文字段名和英文字段名）
        bolt_id = request.bolt_id

        # 解析输入数据
        timestamps = []
        values = []

        for item in request.data:
            if len(item) >= 2:
                timestamps.append(item[0])
                values.append(float(item[1]))

        if len(values) == 0:
            raise HTTPException(status_code=400, detail="数据为空")

        # 执行预测
        result = service.predict_bolt(
            bolt_id=bolt_id,
            data=np.array(values),
            timestamps=timestamps
        )

        return BoltPredictionResponse(
            bolt_id=bolt_id,
            status=result['status'],
            status_code=result['status_code'],
            confidence=result['confidence'],
            risk_score=result['risk_score'],
            risk_level=result['risk_level'],
            diagnosis=result['diagnosis'],
            recommendations=result['recommendations'],
            prediction_time=datetime.now(),
            model_version_id=result.get('model_version_id'),
            model_version=result.get('model_version'),
            review_task_id=result.get('review_task_id'),
            diagnostic_report_id=result.get('diagnostic_report_id'),
            diagnostic_report=result.get('diagnostic_report'),
        )

    except Exception as e:
        logger.error(f"螺栓预测失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 法兰面预测 ====================

@router.post(
    "/predict/flange",
    response_model=FlangePredictionResponse,
    tags=["预测"],
    summary="法兰面状态预测"
)
async def predict_flange(request: FlangePredictionRequest):
    """
    预测法兰面的整体状态

    基于法兰面上所有螺栓的预紧力数据，预测法兰面状态。
    """
    try:
        service = get_prediction_service()

        # 获取法兰面ID
        flange_id = request.flange_id

        # 解析多螺栓数据
        multi_bolt_data = []

        for bolt_data in request.data:
            values = []
            for item in bolt_data:
                if len(item) >= 2:
                    values.append(float(item[1]))
            if values:
                multi_bolt_data.append(np.array(values))

        if len(multi_bolt_data) == 0:
            raise HTTPException(status_code=400, detail="数据为空")

        # 执行预测
        result = service.predict_flange(
            flange_id=flange_id,
            multi_bolt_data=multi_bolt_data
        )

        return FlangePredictionResponse(
            flange_id=flange_id,
            status=result['status'],
            status_code=result['status_code'],
            confidence=result['confidence'],
            risk_score=result['risk_score'],
            risk_level=result['risk_level'],
            bolt_count=len(multi_bolt_data),
            attention_weights=result.get('attention_weights'),
            diagnosis=result['diagnosis'],
            recommendations=result['recommendations'],
            prediction_time=datetime.now(),
            model_version_id=result.get('model_version_id'),
            model_version=result.get('model_version'),
            review_task_id=result.get('review_task_id'),
            diagnostic_report_id=result.get('diagnostic_report_id'),
            diagnostic_report=result.get('diagnostic_report'),
        )

    except Exception as e:
        logger.error(f"法兰面预测失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 风险评估 ====================

@router.post(
    "/risk/assess",
    response_model=RiskAssessmentResponse,
    tags=["风险评估"],
    summary="风险评估"
)
async def assess_risk(request: RiskAssessmentRequest):
    """
    评估节点（螺栓或法兰面）的风险

    返回风险评分(1-10)和风险等级(低/中/高)。
    """
    try:
        service = get_prediction_service()

        # 解析数据
        values = []
        for item in request.data:
            if len(item) >= 2:
                values.append(float(item[1]))

        if len(values) == 0:
            raise HTTPException(status_code=400, detail="数据为空")

        # 执行评估
        result = service.assess_risk(
            node_id=request.node_id,
            node_type=request.node_type,
            data=np.array(values)
        )

        return RiskAssessmentResponse(
            node_id=request.node_id,
            node_type=request.node_type,
            risk_score=result['risk_score'],
            risk_level=result['risk_level'],
            factors=result['factors'],
            diagnosis=result['diagnosis'],
            recommendations=result['recommendations'],
            confidence=result['confidence']
        )

    except Exception as e:
        logger.error(f"风险评估失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 月度预测 ====================

@router.post(
    "/forecast/monthly",
    response_model=MonthlyForecastResponse,
    tags=["预测"],
    summary="月度趋势预测"
)
async def forecast_monthly(request: MonthlyForecastRequest):
    """
    预测未来30天的状态趋势

    使用Prophet时间序列模型进行趋势预测。
    """
    try:
        service = get_prediction_service()

        result = service.forecast_monthly(
            node_id=request.node_id,
            node_type=request.node_type,
            days=request.forecast_days
        )

        return MonthlyForecastResponse(
            node_id=request.node_id,
            node_type=request.node_type,
            pw_type=result['pw_type'],
            fault_type=result.get('fault_type'),
            begin_time=result.get('begin_time'),
            end_time=result.get('end_time'),
            confidence=result['confidence'],
            rec_measures=result['rec_measures'],
            forecast_dates=result['forecast_dates'],
            forecast_values=result['forecast_values'].tolist() if hasattr(result['forecast_values'], 'tolist') else result['forecast_values']
        )

    except Exception as e:
        logger.error(f"月度预测失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 模型训练 ====================

@router.post(
    "/model/train",
    response_model=TrainingResponse,
    tags=["模型管理"],
    summary="训练模型"
)
async def train_model(
    request: TrainingRequest,
    background_tasks: BackgroundTasks
):
    """
    训练或重新训练模型

    可以选择训练特定节点的模型或所有模型。
    训练任务在后台执行。
    """
    try:
        service = get_training_service()

        # 在后台执行训练
        background_tasks.add_task(
            service.train_model,
            model_type=request.model_type,
            node_id=request.node_id,
            force_retrain=request.force_retrain
        )

        return TrainingResponse(
            model_type=request.model_type,
            node_id=request.node_id,
            status="started",
            message="训练任务已启动，将在后台执行",
            training_time=0,
            metrics=None
        )

    except Exception as e:
        logger.error(f"启动训练失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/model/info/{model_type}/{node_id}",
    response_model=ModelInfoResponse,
    tags=["模型管理"],
    summary="获取模型信息"
)
async def get_model_info(model_type: str, node_id: str):
    """
    获取指定模型的信息

    包括训练状态、最后训练时间、验证准确率等。
    """
    try:
        service = get_training_service()

        info = service.get_model_info(model_type, node_id)

        return ModelInfoResponse(
            model_type=model_type,
            node_id=node_id,
            is_trained=info['is_trained'],
            last_training_time=info.get('last_training_time'),
            training_samples=info.get('training_samples'),
            validation_accuracy=info.get('validation_accuracy')
        )

    except Exception as e:
        logger.error(f"获取模型信息失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 策略配置 ====================

@router.post(
    "/strategy/config",
    response_model=StrategyConfigResponse,
    tags=["配置"],
    summary="配置预警策略"
)
async def config_strategy(request: StrategyConfigRequest):
    """
    配置预警策略

    策略1: 应报尽报，可能误报
    策略2: 精准报警，可能漏报
    """
    try:
        # 更新配置（这里简化处理，实际应该持久化）
        strategy_config = config.get('warning_strategy', {})

        strategy_type = request.strategy_type

        if strategy_type == 1:
            confidence_threshold = request.confidence_threshold or 0.7
            false_positive_threshold = request.false_positive_threshold or 0.05
            false_negative_threshold = None
        else:
            confidence_threshold = request.confidence_threshold or 0.95
            false_positive_threshold = None
            false_negative_threshold = request.false_negative_threshold or 0.10

        return StrategyConfigResponse(
            strategy_type=strategy_type,
            confidence_threshold=confidence_threshold,
            false_positive_threshold=false_positive_threshold,
            false_negative_threshold=false_negative_threshold,
            updated_at=datetime.now()
        )

    except Exception as e:
        logger.error(f"策略配置失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 批量预测 ====================

@router.post(
    "/predict/batch",
    tags=["预测"],
    summary="批量预测"
)
async def batch_predict(
    node_type: str,
    background_tasks: BackgroundTasks
):
    """
    从数据库读取数据并批量预测

    自动读取所有需要预测的节点数据并执行预测。
    """
    try:
        service = get_prediction_service()

        # 在后台执行批量预测
        background_tasks.add_task(
            service.batch_predict_from_db,
            node_type=node_type
        )

        return {
            "status": "started",
            "message": f"批量{node_type}预测任务已启动",
            "timestamp": datetime.now()
        }

    except Exception as e:
        logger.error(f"批量预测启动失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 模型注册中心 ====================

@router.get("/model/registry", tags=["模型注册中心"], summary="列出模型版本")
async def list_model_versions(
    model_type: Optional[str] = None,
    node_id: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
):
    """列出模型版本记录，支持按类型/节点/状态筛选"""
    try:
        versions = model_registry_service.list_versions(
            model_type=model_type, node_id=node_id, status=status,
            limit=limit, offset=offset,
        )
        return {"total": len(versions), "items": versions}
    except Exception as e:
        logger.error(f"查询模型版本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model/registry/active", tags=["模型注册中心"], summary="查询当前生效版本")
async def get_active_model(model_type: str, node_id: str):
    """查询某节点当前生效的模型版本"""
    try:
        active = model_registry_service.get_active_version(model_type, node_id)
        if active is None:
            raise HTTPException(status_code=404, detail=f"未找到模型版本: {model_type}/{node_id}")
        return active
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"查询生效版本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model/registry/{version_id}", tags=["模型注册中心"], summary="查询模型版本详情")
async def get_model_version(version_id: int):
    """按ID查询模型版本详情"""
    try:
        record = model_registry_service.get_version_by_id(version_id)
        if record is None:
            raise HTTPException(status_code=404, detail="模型版本不存在")
        return record
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"查询模型版本详情失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/model/registry/activate", tags=["模型注册中心"], summary="激活/切换模型版本")
async def activate_model_version(request: ModelActivateRequest):
    """
    将指定版本设为当前正式生效版本。
    同一节点其他 active 版本自动变为 rolled_back。
    """
    try:
        result = model_registry_service.activate(request.version_id)
        if result is None:
            raise HTTPException(status_code=404, detail="版本不存在或数据库不可用")
        return {"status": "ok", "message": "模型版本已激活", "version": result}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"激活模型版本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/model/registry/rollback", tags=["模型注册中心"], summary="回退到历史版本")
async def rollback_model(request: ModelRollbackRequest):
    """
    回退到某个历史版本并将其设为当前生效版本。
    """
    try:
        result = model_registry_service.rollback(
            model_type=request.model_type,
            node_id=request.node_id,
            target_version_id=request.target_version_id,
            target_version=request.target_version,
        )
        if result is None:
            raise HTTPException(status_code=404, detail="目标版本不存在")
        return {"status": "ok", "message": "模型已回退", "version": result}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"模型回退失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/model/registry/status", tags=["模型注册中心"], summary="更新版本状态")
async def update_model_status(request: ModelStatusUpdateRequest):
    """手动更新版本状态（归档/标记实验等）"""
    try:
        result = model_registry_service.update_status(
            request.version_id, request.new_status, request.notes
        )
        if result is None:
            raise HTTPException(status_code=404, detail="版本不存在")
        return {"status": "ok", "version": result}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"更新版本状态失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 数据漂移监控 ====================

@router.post("/drift/analyze", tags=["数据漂移监控"], summary="分析单节点漂移")
async def analyze_drift(request: DriftAnalysisRequest):
    """对单个节点执行漂移分析并持久化结果"""
    try:
        result = drift_monitor_service.analyze_node(
            node_type=request.node_type,
            node_id=request.node_id,
            window_days=request.window_days,
            persist=True,
        )
        if result is None:
            raise HTTPException(status_code=503, detail="漂移监控未启用或服务不可用")
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"漂移分析失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/drift/run-all", tags=["数据漂移监控"], summary="执行全量漂移扫描")
async def run_all_drift(background_tasks: BackgroundTasks):
    """后台扫描所有节点（1/7/30天窗口），漂移明显时自动创建重训任务"""
    try:
        background_tasks.add_task(drift_monitor_service.run_all_nodes)
        return {"status": "started", "message": "全量漂移扫描已在后台启动"}
    except Exception as e:
        logger.error(f"启动漂移扫描失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/drift/results", tags=["数据漂移监控"], summary="查询漂移分析结果")
async def list_drift_results(
    node_type: Optional[str] = None,
    node_id: Optional[str] = None,
    level: Optional[str] = None,
    limit: int = 100,
):
    """查询历史漂移分析结果"""
    try:
        from app.utils.database import DriftAnalysis as DA
        from app.utils.database import get_db as _get_db
        with _get_db() as db:
            if db is None:
                return {"items": [], "message": "数据库不可用"}
            query = db.query(DA)
            if node_type:
                query = query.filter(DA.node_type == node_type)
            if node_id:
                query = query.filter(DA.node_id == node_id)
            if level:
                query = query.filter(DA.drift_level == level)
            rows = query.order_by(DA.id.desc()).limit(limit).all()
            items = []
            for r in rows:
                items.append({
                    'id': r.id, 'node_type': r.node_type, 'node_id': r.node_id,
                    'window': r.window, 'drift_level': r.drift_level,
                    'input_drift_score': r.input_drift_score,
                    'output_drift_score': r.output_drift_score,
                    'triggered_retrain': r.triggered_retrain,
                    'retrain_task_id': r.retrain_task_id,
                    'summary': r.summary,
                    'analyzed_at': r.analyzed_at.isoformat() if r.analyzed_at else None,
                })
            return {"total": len(items), "items": items}
    except Exception as e:
        logger.error(f"查询漂移结果失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 重训任务 ====================

@router.get("/retrain/tasks", tags=["重训任务"], summary="列出重训任务")
async def list_retrain_tasks(
    status: Optional[str] = None,
    model_type: Optional[str] = None,
    limit: int = 100,
):
    """列出待处理/处理中/已完成的重训任务"""
    try:
        from app.utils.database import RetrainTask as RT, get_db as _get_db
        with _get_db() as db:
            if db is None:
                return {"items": []}
            query = db.query(RT)
            if status:
                query = query.filter(RT.status == status)
            if model_type:
                query = query.filter(RT.model_type == model_type)
            rows = query.order_by(RT.id.desc()).limit(limit).all()
            items = []
            for r in rows:
                items.append({
                    'id': r.id, 'model_type': r.model_type, 'node_type': r.node_type,
                    'node_id': r.node_id, 'trigger_source': r.trigger_source,
                    'reason': r.reason, 'status': r.status, 'priority': r.priority,
                    'params': r.params, 'result_model_version_id': r.result_model_version_id,
                    'created_at': r.created_at.isoformat() if r.created_at else None,
                    'completed_at': r.completed_at.isoformat() if r.completed_at else None,
                    'result_message': r.result_message,
                })
            return {"total": len(items), "items": items}
    except Exception as e:
        logger.error(f"查询重训任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/retrain/tasks", tags=["重训任务"], summary="手动创建重训任务")
async def create_retrain_task(request: RetrainTaskCreateRequest):
    """手动创建一条重训任务"""
    try:
        from app.utils.database import RetrainTask as RT, get_db as _get_db
        with _get_db() as db:
            if db is None:
                raise HTTPException(status_code=503, detail="数据库不可用")
            task = RT(
                model_type=request.model_type,
                node_type=request.model_type,
                node_id=request.node_id,
                trigger_source='manual',
                reason=request.reason,
                status='pending',
                priority=request.priority,
                params=request.params or {},
                created_at=datetime.now(),
                updated_at=datetime.now(),
            )
            db.add(task)
            db.flush()
            return {"status": "ok", "task_id": task.id, "message": "重训任务已创建"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"创建重训任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/retrain/tasks/update", tags=["重训任务"], summary="更新重训任务状态")
async def update_retrain_task(request: RetrainTaskUpdateRequest):
    """更新重训任务状态（算法组完成训练后回调）"""
    try:
        from app.utils.database import RetrainTask as RT, get_db as _get_db
        with _get_db() as db:
            if db is None:
                raise HTTPException(status_code=503, detail="数据库不可用")
            task = db.query(RT).filter(RT.id == request.task_id).first()
            if task is None:
                raise HTTPException(status_code=404, detail="任务不存在")
            task.status = request.status
            if request.result_message:
                task.result_message = request.result_message
            if request.result_model_version_id:
                task.result_model_version_id = request.result_model_version_id
            if request.status in ('done', 'failed', 'cancelled'):
                task.completed_at = datetime.now()
            task.updated_at = datetime.now()
            db.flush()
            return {"status": "ok", "message": "任务状态已更新"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"更新重训任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 告警复核闭环 ====================

@router.get("/review/tasks", tags=["告警复核"], summary="列出复核任务")
async def list_review_tasks(
    node_type: Optional[str] = None,
    node_id: Optional[str] = None,
    review_status: Optional[str] = None,
    ground_truth_label: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
):
    """列出复核任务，支持按节点/状态/标签筛选"""
    try:
        tasks = review_service.list_tasks(
            node_type=node_type, node_id=node_id,
            review_status=review_status, ground_truth_label=ground_truth_label,
            limit=limit, offset=offset,
        )
        return {"total": len(tasks), "items": tasks}
    except Exception as e:
        logger.error(f"查询复核任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/review/tasks/{task_id}", tags=["告警复核"], summary="查询复核任务详情")
async def get_review_task(task_id: int):
    try:
        task = review_service.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="复核任务不存在")
        return task
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"查询复核任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/review/transition", tags=["告警复核"], summary="流转复核任务状态")
async def transition_review_task(request: ReviewTransitionRequest):
    """
    流转复核任务状态: pending→accepted→checking→confirmed_anomaly/confirmed_false→closed
    """
    try:
        result = review_service.transition(
            task_id=request.task_id,
            to_status=request.to_status,
            reviewer=request.reviewer,
            site_note=request.site_note,
        )
        if result is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        return {"status": "ok", "task": result}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"流转复核任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/review/conclusion", tags=["告警复核"], summary="提交复核结论")
async def submit_review_conclusion(request: ReviewConclusionRequest):
    """
    提交复核结论并写入回流标签。
    标签: true_anomaly(真异常)/false_alarm(误报)/missed(漏报)/severe(更严重问题)/normal(正常)
    """
    try:
        result = review_service.submit_conclusion(
            task_id=request.task_id,
            ground_truth_label=request.ground_truth_label,
            conclusion=request.conclusion,
            reviewer=request.reviewer,
            site_note=request.site_note,
            is_high_value=request.is_high_value,
        )
        if result is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        return {"status": "ok", "task": result}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"提交复核结论失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/review/missed", tags=["告警复核"], summary="人工补录漏报")
async def report_missed(request: MissedReportRequest):
    """
    人工补录漏报：现场发现模型未预警的异常，补录进复核闭环。

    补录的任务自动标记为 missed（漏报），is_high_value=True，
    进入 confirmed_anomaly 状态，后续可走维修/关闭流程，
    数据会回流用于模型迭代。
    """
    try:
        task = review_service.create_manual_missed(
            node_type=request.node_type,
            node_id=request.node_id,
            detect_time=request.detect_time,
            description=request.description,
            actual_status_code=request.actual_status_code,
            reporter=request.reporter,
            model_version_id=request.model_version_id,
        )
        if task is None:
            raise HTTPException(status_code=503, detail="补录失败，服务不可用")
        return {"status": "ok", "message": "漏报已补录", "task": task}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"补录漏报失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/review/samples", tags=["告警复核"], summary="筛选回流样本")
async def list_review_samples(
    sample_type: str = "false_alarm",
    node_type: Optional[str] = None,
    limit: int = 100,
):
    """
    筛出用于模型分析的样本:
    - false_alarm: 误报样本
    - missed: 漏报样本
    - true_anomaly: 真异常样本
    - high_value: 高价值难例
    """
    try:
        samples = review_service.list_samples(
            sample_type=sample_type, node_type=node_type, limit=limit
        )
        return {"sample_type": sample_type, "total": len(samples), "items": samples}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"查询样本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/review/stats", tags=["告警复核"], summary="复核统计概览")
async def review_stats():
    """复核任务统计：总数、按状态分布、按标签分布、高价值难例数"""
    try:
        return review_service.stats()
    except Exception as e:
        logger.error(f"查询复核统计失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 诊断报告 ====================

@router.post("/diagnostic/generate", tags=["诊断报告"], summary="手动生成诊断报告")
async def generate_diagnostic(request: DiagnosticGenerateRequest):
    """
    手动生成诊断报告（不依赖预测结果）。
    螺栓传入一维 data，法兰面传入三维 data。
    """
    try:
        import numpy as _np
        if request.node_type == 'bolt':
            values = []
            for item in (request.data or []):
                if len(item) >= 2:
                    values.append(float(item[1]))
            if not values:
                raise HTTPException(status_code=400, detail="螺栓数据为空")
            report = diagnostic_service.generate_bolt_report(
                bolt_id=request.node_id,
                data=_np.array(values),
                status_code=request.status_code,
                confidence=request.confidence,
                risk_score=request.risk_score,
                risk_level=request.risk_level,
                diagnosis=request.diagnosis,
                recommendations=request.recommendations,
                persist=False,
            )
        elif request.node_type == 'flange':
            multi = []
            for bolt_series in (request.data or []):
                vals = []
                for item in bolt_series:
                    if len(item) >= 2:
                        vals.append(float(item[1]))
                if vals:
                    multi.append(_np.array(vals))
            if not multi:
                raise HTTPException(status_code=400, detail="法兰面数据为空")
            report = diagnostic_service.generate_flange_report(
                flange_id=request.node_id,
                multi_bolt_data=multi,
                status_code=request.status_code,
                confidence=request.confidence,
                risk_score=request.risk_score,
                risk_level=request.risk_level,
                diagnosis=request.diagnosis,
                recommendations=request.recommendations,
                persist=False,
            )
        else:
            raise HTTPException(status_code=400, detail="node_type 必须是 bolt 或 flange")
        return report
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"生成诊断报告失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/diagnostic/reports", tags=["诊断报告"], summary="列出诊断报告")
async def list_diagnostic_reports(
    node_type: Optional[str] = None,
    node_id: Optional[str] = None,
    limit: int = 50,
):
    """列出历史诊断报告"""
    try:
        reports = diagnostic_service.list_reports(
            node_type=node_type, node_id=node_id, limit=limit
        )
        return {"total": len(reports), "items": reports}
    except Exception as e:
        logger.error(f"查询诊断报告失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/diagnostic/reports/{report_id}", tags=["诊断报告"], summary="查询诊断报告详情")
async def get_diagnostic_report(report_id: int):
    try:
        report = diagnostic_service.get_report(report_id)
        if report is None:
            raise HTTPException(status_code=404, detail="诊断报告不存在")
        return report
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"查询诊断报告失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))
