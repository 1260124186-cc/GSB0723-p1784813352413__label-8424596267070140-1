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
    ModelVersionListResponse, SetActiveVersionRequest, UpdateStageRequest,
    DriftAnalyzeRequest, DriftAnalyzeResponse,
    ReviewSubmitRequest,
    DiagnosisReportResponse
)
from app.services.prediction_service import PredictionService
from app.services.training_service import TrainingService
from app.utils.config import config
from app import __version__


# 创建路由器
router = APIRouter()

# 服务实例
prediction_service = None
training_service = None
_model_registry_service = None
_drift_service = None
_review_service = None
_diagnosis_service = None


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
    global _model_registry_service
    if _model_registry_service is None:
        from app.services.model_registry_service import ModelRegistryService
        _model_registry_service = ModelRegistryService()
    return _model_registry_service


def get_drift_service():
    """获取漂移监控服务实例"""
    global _drift_service
    if _drift_service is None:
        from app.services.drift_service import DriftService
        _drift_service = DriftService()
    return _drift_service


def get_review_service():
    """获取复核闭环服务实例"""
    global _review_service
    if _review_service is None:
        from app.services.review_service import ReviewService
        _review_service = ReviewService()
    return _review_service


def get_diagnosis_service():
    """获取诊断报告引擎实例"""
    global _diagnosis_service
    if _diagnosis_service is None:
        from app.services.diagnosis_service import DiagnosisService
        _diagnosis_service = DiagnosisService()
    return _diagnosis_service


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
            prediction_time=datetime.now(),
            model_id=result.get('model_id'),
            model_version=result.get('model_version'),
            diagnosis_summary=result.get('diagnosis_summary'),
            diagnosis_report=result.get('diagnosis_report'),
            prediction_id=result.get('prediction_id'),
            review_task_id=result.get('review_task_id')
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
            prediction_time=datetime.now(),
            model_id=result.get('model_id'),
            model_version=result.get('model_version'),
            diagnosis_summary=result.get('diagnosis_summary'),
            diagnosis_report=result.get('diagnosis_report'),
            prediction_id=result.get('prediction_id'),
            review_task_id=result.get('review_task_id')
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


# ==================== 模型注册中心（增强版） ====================

@router.get(
    "/registry/versions/{model_type}/{node_id}",
    response_model=ModelVersionListResponse,
    tags=["模型注册中心"],
    summary="查询模型版本列表"
)
async def list_model_versions(model_type: str, node_id: str):
    """
    查询某个螺栓/法兰面的所有历史模型版本

    可看到每个版本的阶段（实验/候选/正式/已回退）、训练时间、数据范围、
    样本量、评估指标，以及当前生效版本。
    """
    try:
        service = get_model_registry_service()
        versions = service.get_all_versions(model_type, node_id)
        active = service.get_active_version(model_type, node_id)
        return ModelVersionListResponse(
            model_type=model_type,
            node_id=node_id,
            active_version=active.get('version') if active else None,
            versions=versions
        )
    except Exception as e:
        logger.error(f"查询模型版本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/registry/active/{model_type}/{node_id}",
    tags=["模型注册中心"],
    summary="查询当前生效版本"
)
async def get_active_model_version(model_type: str, node_id: str):
    """查询某节点当前生效的模型版本（即预测实际使用的版本）"""
    try:
        service = get_model_registry_service()
        active = service.get_active_version(model_type, node_id)
        if active is None:
            raise HTTPException(status_code=404, detail="未找到已登记的模型版本")
        return active
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"查询生效版本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/registry/prediction/{prediction_id}",
    tags=["模型注册中心"],
    summary="追溯历史预测所用模型版本"
)
async def trace_prediction_version(prediction_id: int):
    """
    追溯历史某次预测实际使用的模型版本

    返回该预测记录的节点、状态、置信度，以及所用 model_id/model_version 及
    该版本的训练信息（阶段/训练时间/指标）。
    """
    try:
        service = get_model_registry_service()
        trace = service.get_prediction_trace(prediction_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="预测记录不存在或数据库不可用")
        return trace
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"追溯预测版本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/registry/activate",
    tags=["模型注册中心"],
    summary="切换/回退生效版本"
)
async def set_active_model_version(request: SetActiveVersionRequest):
    """
    将某个历史版本重新设为当前生效版本（支持回退）

    会同步把该版本的模型文件恢复为当前使用文件。
    """
    try:
        service = get_model_registry_service()
        result = service.set_active_version(
            model_type=request.model_type,
            node_id=request.node_id,
            version=request.version,
            restore_file=request.restore_file
        )
        if result is None:
            raise HTTPException(status_code=404, detail="目标版本不存在")
        return {"status": "success", "active_version": result}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"切换生效版本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/registry/stage",
    tags=["模型注册中心"],
    summary="更新版本阶段标记"
)
async def update_model_stage(request: UpdateStageRequest):
    """更新某版本的阶段（实验/候选/正式/归档/已回退）"""
    try:
        service = get_model_registry_service()
        result = service.update_stage(
            model_type=request.model_type,
            node_id=request.node_id,
            version=request.version,
            stage=request.stage
        )
        if result is None:
            raise HTTPException(status_code=404, detail="目标版本不存在")
        return {"status": "success", "version": result}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"更新版本阶段失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 数据漂移监控（增强版） ====================

@router.post(
    "/drift/analyze",
    response_model=DriftAnalyzeResponse,
    tags=["数据漂移监控"],
    summary="触发单节点漂移分析"
)
async def analyze_drift(request: DriftAnalyzeRequest):
    """
    分析某节点最近 1/7/30 天数据与训练基线的偏离程度

    返回分级（无/轻微/明显/严重）、各窗口特征统计、输出漂移，
    达到阈值会自动创建重训任务。
    """
    try:
        service = get_drift_service()
        result = service.analyze_node(request.node_type, request.node_id)
        return DriftAnalyzeResponse(**{
            'node_type': result['node_type'],
            'node_id': result['node_id'],
            'baseline_available': result['baseline_available'],
            'overall_drift_level': result['overall_drift_level'],
            'overall_drift_score': result['overall_drift_score'],
            'need_retrain': result['need_retrain'],
            'windows': result['windows'],
            'output_drift': result['output_drift'],
            'analyzed_at': result.get('analyzed_at'),
            'report_id': result.get('report_id'),
        })
    except Exception as e:
        logger.error(f"漂移分析失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/drift/analyze-all",
    tags=["数据漂移监控"],
    summary="批量触发漂移分析"
)
async def analyze_drift_all(node_type: str, background_tasks: BackgroundTasks):
    """对所有螺栓或法兰面节点批量执行漂移分析（后台执行）"""
    try:
        service = get_drift_service()
        model_type = 'bolt' if node_type in ('螺栓', 'bolt') else 'flange'
        background_tasks.add_task(service.analyze_all, model_type)
        return {"status": "started", "message": f"{node_type}漂移分析已启动",
                "timestamp": datetime.now()}
    except Exception as e:
        logger.error(f"批量漂移分析启动失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/drift/reports",
    tags=["数据漂移监控"],
    summary="查询漂移报告"
)
async def list_drift_reports(
    node_type: Optional[str] = None,
    node_id: Optional[str] = None,
    limit: int = 20
):
    """查询历史漂移报告"""
    try:
        service = get_drift_service()
        return {"reports": service.get_reports(node_type, node_id, limit)}
    except Exception as e:
        logger.error(f"查询漂移报告失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/drift/retrain-tasks",
    tags=["数据漂移监控"],
    summary="查询重训任务"
)
async def list_retrain_tasks(status: Optional[str] = None, limit: int = 50):
    """查询由漂移或复核回流触发的重训任务"""
    try:
        service = get_review_service()
        return {"tasks": service.list_retrain_tasks(status, limit)}
    except Exception as e:
        logger.error(f"查询重训任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/drift/output-distribution/{node_type}/{node_id}",
    tags=["数据漂移监控"],
    summary="分段输出分布对比"
)
async def get_output_distribution(node_type: str, node_id: str):
    """
    按 节点/产线/班次/季节 分段，对比当前窗口与历史基准窗口的输出分布：
    风险评分分位数、置信度分层占比、高等级占比、误报率/漏报率变化。
    """
    try:
        service = get_drift_service()
        return service.analyze_output_drift_segmented(node_type, node_id)
    except Exception as e:
        logger.error(f"分段输出分布对比失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/drift/backtrack-fn",
    tags=["数据漂移监控"],
    summary="触发漏报回溯"
)
async def backtrack_false_negative(
    node_type: str,
    node_id: Optional[str] = None,
    background_tasks: BackgroundTasks = None
):
    """
    从正常/关注级历史结果里回溯识别“没报出来但后来证实有问题”的漏报样本。

    传 node_id 则对单节点同步回溯并返回结果；不传则对该类型全部节点后台批量回溯。
    """
    try:
        from app.services.false_negative_service import FalseNegativeService
        svc = FalseNegativeService()
        if node_id:
            nt = '螺栓' if node_type in ('螺栓', 'bolt') else '法兰面'
            return svc.backtrack_node(nt, node_id)
        model_type = 'bolt' if node_type in ('螺栓', 'bolt') else 'flange'
        if background_tasks is not None:
            background_tasks.add_task(svc.backtrack_all, model_type)
            return {"status": "started", "message": f"{node_type}漏报回溯已启动",
                    "timestamp": datetime.now()}
        return svc.backtrack_all(model_type)
    except Exception as e:
        logger.error(f"漏报回溯失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 告警复核闭环（增强版） ====================

@router.get(
    "/review/tasks",
    tags=["告警复核"],
    summary="查询复核任务列表"
)
async def list_review_tasks(
    status: Optional[str] = None,
    node_type: Optional[str] = None,
    node_id: Optional[str] = None,
    limit: int = 50
):
    """按状态/节点筛选复核任务"""
    try:
        service = get_review_service()
        return {"tasks": service.list_tasks(status, node_type, node_id, limit)}
    except Exception as e:
        logger.error(f"查询复核任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/review/tasks/{task_id}/submit",
    tags=["告警复核"],
    summary="提交/推进复核结论"
)
async def submit_review(task_id: int, request: ReviewSubmitRequest):
    """
    推进复核状态机并沉淀复核结论

    状态流转：待复核→已受理→现场检查中→已确认异常/已确认误报→已完成维修→已关闭
    """
    try:
        service = get_review_service()
        result = service.submit_review(
            task_id=task_id,
            target_status=request.target_status,
            reviewer=request.reviewer,
            conclusion=request.conclusion,
            field_note=request.field_note,
            label_feedback=request.label_feedback
        )
        if not result['success']:
            raise HTTPException(status_code=400, detail=result['message'])
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"提交复核失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/review/feedback-samples",
    tags=["告警复核"],
    summary="提取可回流样本"
)
async def get_feedback_samples(sample_type: str = "all"):
    """
    提取误报样本、漏报样本、高价值难例，供模型分析与迭代使用

    sample_type: false_positive / false_negative / hard_example / all
    """
    try:
        service = get_review_service()
        return service.get_feedback_samples(sample_type)
    except Exception as e:
        logger.error(f"提取回流样本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 诊断报告引擎（增强版） ====================

@router.get(
    "/diagnosis/reports",
    tags=["诊断报告"],
    summary="查询诊断报告"
)
async def list_diagnosis_reports(
    node_type: Optional[str] = None,
    node_id: Optional[str] = None,
    limit: int = 20
):
    """查询历史诊断报告（含结构化证据与文本摘要）"""
    try:
        service = get_diagnosis_service()
        return {"reports": service.get_reports(node_type, node_id, limit)}
    except Exception as e:
        logger.error(f"查询诊断报告失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/diagnosis/bolt",
    response_model=DiagnosisReportResponse,
    tags=["诊断报告"],
    summary="即席生成螺栓诊断报告"
)
async def diagnose_bolt(request: BoltPredictionRequest):
    """
    对传入的螺栓数据先预测再生成诊断报告

    报告说明近100条数据概况、近24小时均值/斜率/波动率变化、异常点数量、
    与安全区间偏差，以及判级依据。
    """
    try:
        pred = get_prediction_service()
        diag = get_diagnosis_service()

        bolt_id = getattr(request, '螺栓id', None) or request.bolt_id
        values = [float(item[1]) for item in request.data if len(item) >= 2]
        if not values:
            raise HTTPException(status_code=400, detail="数据为空")

        result = pred.predict_bolt(
            bolt_id=bolt_id, data=np.array(values), save_to_db=False)
        report = diag.diagnose_bolt(
            node_id=bolt_id, data=np.array(values),
            status_code=result['status_code'], confidence=result['confidence'],
            risk_score=result['risk_score'], save_to_db=False)
        return DiagnosisReportResponse(**report)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"生成螺栓诊断报告失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/diagnosis/flange",
    response_model=DiagnosisReportResponse,
    tags=["诊断报告"],
    summary="即席生成法兰面诊断报告"
)
async def diagnose_flange(request: FlangePredictionRequest):
    """
    对传入的法兰面多螺栓数据先预测再生成诊断报告

    报告说明参与螺栓数、风险最高的几个螺栓、组内是否不均衡、影响最大的螺栓。
    """
    try:
        pred = get_prediction_service()
        diag = get_diagnosis_service()

        flange_id = getattr(request, '法兰面id', None) or request.flange_id
        multi = []
        for bolt_data in request.data:
            vals = [float(item[1]) for item in bolt_data if len(item) >= 2]
            if vals:
                multi.append(np.array(vals))
        if not multi:
            raise HTTPException(status_code=400, detail="数据为空")

        result = pred.predict_flange(
            flange_id=flange_id, multi_bolt_data=multi, save_to_db=False)
        report = diag.diagnose_flange(
            node_id=flange_id, multi_bolt_data=multi,
            status_code=result['status_code'], confidence=result['confidence'],
            risk_score=result['risk_score'],
            attention_weights=result.get('attention_weights'), save_to_db=False)
        return DiagnosisReportResponse(**report)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"生成法兰面诊断报告失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))
