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
    DriftCheckRequest, DriftCheckResponse, DriftSummaryResponse,
    ReviewAcceptRequest, ReviewSubmitRequest, ReviewStatsResponse
)
from app.services.prediction_service import PredictionService
from app.services.training_service import TrainingService
from app.utils.config import config
from app import __version__


router = APIRouter()

prediction_service = None
training_service = None
model_registry_service = None
drift_monitor_service = None
review_service = None
diagnostic_report_service = None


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


def get_model_registry_service():
    """获取模型注册中心服务实例"""
    global model_registry_service
    if model_registry_service is None:
        from app.services.model_registry_service import ModelRegistryService
        model_registry_service = ModelRegistryService()
    return model_registry_service


def get_drift_monitor_service():
    """获取漂移监控服务实例"""
    global drift_monitor_service
    if drift_monitor_service is None:
        from app.services.drift_monitor_service import DriftMonitorService
        drift_monitor_service = DriftMonitorService()
    return drift_monitor_service


def get_review_service():
    """获取复核服务实例"""
    global review_service
    if review_service is None:
        from app.services.review_service import ReviewService
        review_service = ReviewService()
    return review_service


def get_diagnostic_report_service():
    """获取诊断报告服务实例"""
    global diagnostic_report_service
    if diagnostic_report_service is None:
        from app.services.diagnostic_report_service import DiagnosticReportService
        diagnostic_report_service = DiagnosticReportService()
    return diagnostic_report_service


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

        # 获取螺栓ID（支持中文字段名）
        bolt_id = getattr(request, '螺栓id', None) or request.bolt_id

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
            prediction_time=datetime.now()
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
        flange_id = getattr(request, '法兰面id', None) or request.flange_id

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
            prediction_time=datetime.now()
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

@router.get("/model/registry/versions", tags=["模型管理"], summary="查询模型版本列表")
async def list_model_versions(
    model_type: Optional[str] = None,
    node_id: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 50
):
    """查询模型版本历史列表"""
    try:
        service = get_model_registry_service()
        versions = service.list_versions(model_type, node_id, status, limit)
        return {"versions": versions, "total": len(versions)}
    except Exception as e:
        logger.error(f"查询模型版本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model/registry/active/{model_type}/{node_id}", tags=["模型管理"], summary="获取当前生效版本")
async def get_active_version(model_type: str, node_id: str):
    """获取指定节点当前生效的模型版本"""
    try:
        service = get_model_registry_service()
        version = service.get_active_version(model_type, node_id)
        if not version:
            return {"active_version": None}
        return {"active_version": version}
    except Exception as e:
        logger.error(f"获取当前版本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/model/registry/activate", tags=["模型管理"], summary="激活指定版本")
async def activate_version(request: dict):
    """
    激活指定模型版本为当前生效版本

    - model_type: 模型类型 (bolt/flange)
    - node_id: 节点ID
    - version: 版本号
    """
    try:
        service = get_model_registry_service()
        result = service.activate_version(
            model_type=request.get('model_type'),
            node_id=request.get('node_id'),
            version=request.get('version')
        )
        return result
    except Exception as e:
        logger.error(f"激活版本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/model/registry/rollback", tags=["模型管理"], summary="回退到历史版本")
async def rollback_version(request: dict):
    """回退到指定历史版本"""
    try:
        service = get_model_registry_service()
        result = service.rollback_to_version(
            model_type=request.get('model_type'),
            node_id=request.get('node_id'),
            version=request.get('version')
        )
        return result
    except Exception as e:
        logger.error(f"回退版本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/model/registry/promote", tags=["模型管理"], summary="提升版本状态")
async def promote_version(request: dict):
    """
    提升版本状态（实验 -> 候选 -> 正式）

    - target_status: experiment/candidate/active
    """
    try:
        service = get_model_registry_service()
        result = service.promote_version(
            model_type=request.get('model_type'),
            node_id=request.get('node_id'),
            version=request.get('version'),
            target_status=request.get('target_status', 'candidate')
        )
        return result
    except Exception as e:
        logger.error(f"提升版本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 数据漂移监控 ====================

@router.post("/drift/check", tags=["漂移监控"], summary="执行漂移检测")
async def run_drift_check(request: DriftCheckRequest):
    """对指定节点执行数据漂移检测"""
    try:
        service = get_drift_monitor_service()
        result = service.run_drift_check(
            node_type=request.node_type,
            node_id=request.node_id,
            window_days=request.window_days
        )
        return result
    except Exception as e:
        logger.error(f"漂移检测失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/drift/check-all", tags=["漂移监控"], summary="全量漂移检测")
async def run_all_drift_checks(background_tasks: BackgroundTasks):
    """对所有节点执行漂移检测（后台执行）"""
    try:
        service = get_drift_monitor_service()
        background_tasks.add_task(service.run_all_checks)
        return {
            "status": "started",
            "message": "全量漂移检测任务已启动",
            "timestamp": datetime.now()
        }
    except Exception as e:
        logger.error(f"全量漂移检测启动失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/drift/history/{node_type}/{node_id}", tags=["漂移监控"], summary="获取漂移历史")
async def get_drift_history(
    node_type: str,
    node_id: str,
    days: int = 30,
    limit: int = 100
):
    """获取指定节点的漂移检测历史"""
    try:
        service = get_drift_monitor_service()
        records = service.get_drift_history(node_type, node_id, days, limit)
        return {"node_type": node_type, "node_id": node_id, "records": records}
    except Exception as e:
        logger.error(f"获取漂移历史失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/drift/summary", tags=["漂移监控"], summary="漂移概览")
async def get_drift_summary(days: int = 7):
    """获取最近N天的漂移概览统计"""
    try:
        service = get_drift_monitor_service()
        summary = service.get_drift_summary(days)
        return summary
    except Exception as e:
        logger.error(f"获取漂移概览失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 告警复核闭环 ====================

@router.get("/review/tasks", tags=["复核管理"], summary="查询复核任务列表")
async def list_review_tasks(
    node_type: Optional[str] = None,
    node_id: Optional[str] = None,
    status: Optional[str] = None,
    assignee: Optional[str] = None,
    conclusion: Optional[str] = None,
    limit: int = 100,
    offset: int = 0
):
    """查询复核任务列表，支持多条件筛选"""
    try:
        service = get_review_service()
        result = service.list_tasks(
            node_type=node_type,
            node_id=node_id,
            status=status,
            assignee=assignee,
            conclusion=conclusion,
            limit=limit,
            offset=offset
        )
        return result
    except Exception as e:
        logger.error(f"查询复核任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/review/tasks/{task_id}", tags=["复核管理"], summary="获取复核任务详情")
async def get_review_task(task_id: int):
    """获取单个复核任务详情"""
    try:
        service = get_review_service()
        task = service.get_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="任务不存在")
        return task
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"获取复核任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/review/accept", tags=["复核管理"], summary="受理复核任务")
async def accept_review_task(request: ReviewAcceptRequest):
    """受理指定复核任务"""
    try:
        service = get_review_service()
        result = service.accept_task(request.task_id, request.assignee)
        if result.get('status') == 'failed':
            raise HTTPException(status_code=400, detail=result.get('error', '受理失败'))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"受理任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/review/start-inspection/{task_id}", tags=["复核管理"], summary="开始现场检查")
async def start_inspection(task_id: int):
    """标记复核任务进入现场检查阶段"""
    try:
        service = get_review_service()
        result = service.start_inspection(task_id)
        if result.get('status') == 'failed':
            raise HTTPException(status_code=400, detail=result.get('error', '操作失败'))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"开始检查失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/review/submit", tags=["复核管理"], summary="提交复核结论")
async def submit_review_conclusion(request: ReviewSubmitRequest):
    """
    提交复核结论

    - conclusion: true_anomaly(真异常) / false_positive(误报) / missed(漏报) / severe(严重问题)
    """
    try:
        service = get_review_service()
        result = service.submit_review(
            task_id=request.task_id,
            conclusion=request.conclusion,
            on_site_note=request.on_site_note,
            is_maintenance_completed=request.is_maintenance_completed,
            feedback_text=request.feedback_text
        )
        if result.get('status') == 'failed':
            raise HTTPException(status_code=400, detail=result.get('error', '提交失败'))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"提交复核结论失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/review/maintenance-complete/{task_id}", tags=["复核管理"], summary="标记维修完成")
async def complete_maintenance(task_id: int, note: str = ""):
    """标记复核任务相关维修已完成"""
    try:
        service = get_review_service()
        result = service.complete_maintenance(task_id, note)
        return result
    except Exception as e:
        logger.error(f"标记维修完成失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/review/close/{task_id}", tags=["复核管理"], summary="关闭复核任务")
async def close_review_task(task_id: int):
    """关闭复核任务"""
    try:
        service = get_review_service()
        result = service.close_task(task_id)
        return result
    except Exception as e:
        logger.error(f"关闭任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/review/statistics", tags=["复核管理"], summary="复核统计")
async def get_review_statistics(days: int = 30):
    """获取最近N天的复核统计数据"""
    try:
        service = get_review_service()
        stats = service.get_review_stats(days)
        return stats
    except Exception as e:
        logger.error(f"获取复核统计失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/review/feedback-samples", tags=["复核管理"], summary="获取回流样本")
async def get_feedback_samples(
    sample_type: str = "false_positive",
    limit: int = 100
):
    """
    获取模型迭代用的回流样本数据

    - sample_type: false_positive(误报样本) / true_anomaly(真异常) / hard_cases(难例)
    """
    try:
        service = get_review_service()
        samples = service.get_feedback_samples(sample_type, limit)
        return {"sample_type": sample_type, "samples": samples, "total": len(samples)}
    except Exception as e:
        logger.error(f"获取回流样本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 诊断报告 ====================

@router.get("/diagnostic/{report_id}", tags=["诊断报告"], summary="获取诊断报告")
async def get_diagnostic_report(report_id: int):
    """根据报告ID获取诊断报告详情"""
    try:
        service = get_diagnostic_report_service()
        report = service.get_report(report_id)
        if not report:
            raise HTTPException(status_code=404, detail="报告不存在")
        return report
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"获取诊断报告失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/diagnostic/recent", tags=["诊断报告"], summary="最近诊断报告列表")
async def get_recent_reports(
    node_type: Optional[str] = None,
    node_id: Optional[str] = None,
    limit: int = 20
):
    """获取最近生成的诊断报告列表"""
    try:
        service = get_diagnostic_report_service()
        reports = service.get_recent_reports(node_type, node_id, limit)
        return {"reports": reports, "total": len(reports)}
    except Exception as e:
        logger.error(f"获取报告列表失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 调度器管理 ====================

@router.get("/scheduler/jobs", tags=["系统"], summary="获取定时任务列表")
async def get_scheduler_jobs():
    """获取所有定时任务状态"""
    try:
        from app.schedulers.scheduler import scheduler
        return {"jobs": scheduler.get_jobs()}
    except Exception as e:
        logger.error(f"获取任务列表失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/scheduler/run/{job_id}", tags=["系统"], summary="立即执行定时任务")
async def run_scheduler_job(job_id: str):
    """立即触发执行指定的定时任务"""
    try:
        from app.schedulers.scheduler import scheduler
        success = scheduler.run_job_now(job_id)
        if success:
            return {"status": "triggered", "job_id": job_id}
        raise HTTPException(status_code=404, detail="任务不存在")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"触发任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 预测记录查询与全链路追踪 ====================

def get_trace_service():
    """获取预测追踪服务实例"""
    from app.services.prediction_trace_service import PredictionTraceService
    return PredictionTraceService()


@router.get("/trace/prediction/{record_id}", tags=["追踪查询"], summary="查询单次预测详情")
async def get_prediction_detail(record_id: int):
    """
    查询单次预测的完整信息，包含：
    - 预测结果（状态、置信度、风险评分、输入统计）
    - 使用的模型版本详情
    - 关联的复核任务（如有）和复核结论
    - 关联的诊断报告（证据点、文本摘要）
    """
    try:
        svc = get_trace_service()
        result = svc.get_prediction_record(record_id)
        if not result:
            raise HTTPException(status_code=404, detail="预测记录不存在")
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"查询预测详情失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/trace/predictions", tags=["追踪查询"], summary="查询历史预测记录")
async def list_predictions(
    node_type: Optional[str] = None,
    node_id: Optional[str] = None,
    status_code: Optional[int] = None,
    model_version: Optional[str] = None,
    days: Optional[int] = None,
    limit: int = 100,
    offset: int = 0
):
    """
    查询历史预测记录，支持按节点、状态、模型版本、时间范围筛选
    """
    try:
        svc = get_trace_service()
        from datetime import datetime, timedelta
        start_time = None
        end_time = None
        if days:
            start_time = datetime.now() - timedelta(days=days)

        result = svc.list_prediction_records(
            node_type=node_type,
            node_id=node_id,
            status_code=status_code,
            model_version=model_version,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            offset=offset
        )
        return result
    except Exception as e:
        logger.error(f"查询预测记录失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/trace/retraining-tasks", tags=["追踪查询"], summary="查询重训任务列表")
async def list_retraining_tasks(
    status: Optional[str] = None,
    model_type: Optional[str] = None,
    node_id: Optional[str] = None,
    trigger_reason: Optional[str] = None,
    limit: int = 100,
    offset: int = 0
):
    """
    查询待重训/已完成的重训任务列表

    - status: pending/running/completed/failed
    - trigger_reason: drift/manual/scheduled
    """
    try:
        svc = get_trace_service()
        result = svc.list_retraining_tasks(
            status=status,
            model_type=model_type,
            node_id=node_id,
            trigger_reason=trigger_reason,
            limit=limit,
            offset=offset
        )
        return result
    except Exception as e:
        logger.error(f"查询重训任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/trace/retraining-tasks/{task_id}/update", tags=["追踪查询"], summary="更新重训任务状态")
async def update_retraining_task(task_id: int, request: dict):
    """
    更新重训任务状态

    请求体:
    - status: pending/running/completed/failed
    - new_model_version: （完成时）新训练的版本号
    - result_metrics: （完成时）训练指标
    - error_message: （失败时）错误信息
    """
    try:
        svc = get_trace_service()
        result = svc.update_retraining_task(
            task_id=task_id,
            status=request.get('status', ''),
            new_model_version=request.get('new_model_version'),
            error_message=request.get('error_message'),
            result_metrics=request.get('result_metrics')
        )
        if result.get('status') == 'failed':
            raise HTTPException(status_code=400, detail=result.get('error', '更新失败'))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"更新重训任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/trace/node/{node_type}/{node_id}", tags=["追踪查询"], summary="节点全链路追踪")
async def get_node_full_trace(
    node_type: str,
    node_id: str,
    days: int = 7
):
    """
    获取指定节点的完整追踪视图，包含：
    - 近期预测记录及状态统计
    - 漂移检测历史及触发的重训
    - 复核任务及结论统计
    - 模型版本历史
    """
    try:
        svc = get_trace_service()
        result = svc.get_node_full_trace(node_type, node_id, days)
        if not result:
            raise HTTPException(status_code=404, detail="节点数据不存在")
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"获取节点追踪失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))
