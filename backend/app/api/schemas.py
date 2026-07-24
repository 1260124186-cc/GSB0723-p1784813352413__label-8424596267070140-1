"""
API请求和响应模型定义

使用Pydantic定义API的输入输出数据结构。

包含:
- 螺栓预测请求/响应
- 法兰面预测请求/响应
- 风险评估请求/响应
- 模型训练请求/响应
"""

from datetime import datetime
from typing import List, Optional, Any, Dict
from pydantic import BaseModel, Field


# ==================== 基础模型 ====================

class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = "healthy"
    version: str
    timestamp: datetime


class ErrorResponse(BaseModel):
    """错误响应"""
    code: int
    message: str
    detail: Optional[str] = None


# ==================== 螺栓预测 ====================

class BoltPredictionRequest(BaseModel):
    """
    螺栓预测请求

    Attributes:
        bolt_id: 螺栓唯一标识（JSON中可用"螺栓id"或"bolt_id"）
        data: 预紧力时序数据 [[时间, 预紧力], ...]
    """
    bolt_id: str = Field(..., description="螺栓唯一标识", alias="螺栓id")
    data: List[List[Any]] = Field(
        ...,
        description="预紧力时序数据，每个元素为[时间字符串, 预紧力值]",
        min_length=1
    )

    model_config = {"populate_by_name": True, "json_schema_extra": {
            "example": {
                "螺栓id": "B001",
                "data": [
                    ["20250201 00:00:00", 400.00],
                    ["20250201 00:01:00", 401.50],
                    ["20250201 00:02:00", 399.80]
                ]
            }
        }}


class BoltPredictionResponse(BaseModel):
    """
    螺栓预测响应

    Attributes:
        bolt_id: 螺栓ID
        status: 预测状态
        status_code: 状态代码
        confidence: 置信度
        risk_score: 风险评分
        risk_level: 风险等级
        diagnosis: 诊断结论
        recommendations: 推荐措施
        prediction_time: 预测时间
        model_version_id: 使用的模型版本ID
        model_version: 使用的模型版本号
        review_task_id: 自动创建的复核任务ID（高等级预测时）
        diagnostic_report_id: 诊断报告ID（高等级预测时）
        diagnostic_report: 诊断报告文本摘要
    """
    bolt_id: str
    status: str
    status_code: int
    confidence: float
    risk_score: float
    risk_level: str
    diagnosis: str
    recommendations: List[str]
    prediction_time: datetime
    model_version_id: Optional[int] = None
    model_version: Optional[str] = None
    review_task_id: Optional[int] = None
    diagnostic_report_id: Optional[int] = None
    diagnostic_report: Optional[str] = None


# ==================== 法兰面预测 ====================

class FlangePredictionRequest(BaseModel):
    """
    法兰面预测请求

    Attributes:
        flange_id: 法兰面唯一标识（JSON中可用"法兰面id"或"flange_id"）
        data: 多螺栓预紧力时序数据
    """
    flange_id: str = Field(..., description="法兰面唯一标识", alias="法兰面id")
    data: List[List[List[Any]]] = Field(
        ...,
        description="多螺栓预紧力数据，三维数组[螺栓][时间点][时间,预紧力]"
    )

    model_config = {"populate_by_name": True, "json_schema_extra": {
            "example": {
                "法兰面id": "F001",
                "data": [
                    [["20250201 00:00:00", 605], ["20250201 00:01:00", 509]],
                    [["20250201 00:00:00", 598], ["20250201 00:01:00", 594]]
                ]
            }
        }}


class FlangePredictionResponse(BaseModel):
    """法兰面预测响应"""
    flange_id: str
    status: str
    status_code: int
    confidence: float
    risk_score: float
    risk_level: str
    bolt_count: int
    attention_weights: Optional[List[float]] = None
    diagnosis: str
    recommendations: List[str]
    prediction_time: datetime
    model_version_id: Optional[int] = None
    model_version: Optional[str] = None
    review_task_id: Optional[int] = None
    diagnostic_report_id: Optional[int] = None
    diagnostic_report: Optional[str] = None


# ==================== 风险评估 ====================

class RiskAssessmentRequest(BaseModel):
    """风险评估请求"""
    node_id: str = Field(..., description="节点ID（螺栓或法兰面）")
    node_type: str = Field(..., description="节点类型: bolt/flange")
    data: List[List[Any]] = Field(..., description="预紧力时序数据")


class RiskAssessmentResponse(BaseModel):
    """风险评估响应"""
    node_id: str
    node_type: str
    risk_score: float
    risk_level: str
    factors: List[str]
    diagnosis: str
    recommendations: List[str]
    confidence: float


# ==================== 月度预测 ====================

class MonthlyForecastRequest(BaseModel):
    """月度预测请求"""
    node_id: str
    node_type: str
    forecast_days: int = Field(default=30, ge=1, le=90)


class MonthlyForecastResponse(BaseModel):
    """月度预测响应"""
    node_id: str
    node_type: str
    pw_type: str
    fault_type: Optional[str]
    begin_time: Optional[datetime]
    end_time: Optional[datetime]
    confidence: float
    rec_measures: str
    forecast_dates: List[datetime]
    forecast_values: List[float]


# ==================== 模型管理 ====================

class TrainingRequest(BaseModel):
    """模型训练请求"""
    model_type: str = Field(..., description="模型类型: bolt/flange")
    node_id: Optional[str] = Field(None, description="节点ID，空则训练所有")
    force_retrain: bool = Field(default=False, description="是否强制重新训练")


class TrainingResponse(BaseModel):
    """模型训练响应"""
    model_type: str
    node_id: Optional[str]
    status: str
    message: str
    training_time: float
    metrics: Optional[Dict[str, float]] = None


class ModelInfoResponse(BaseModel):
    """模型信息响应"""
    model_type: str
    node_id: str
    is_trained: bool
    last_training_time: Optional[datetime]
    training_samples: Optional[int]
    validation_accuracy: Optional[float]


# ==================== 策略配置 ====================

class StrategyConfigRequest(BaseModel):
    """预警策略配置请求"""
    strategy_type: int = Field(..., ge=1, le=2, description="策略类型: 1=应报尽报, 2=精准报警")
    confidence_threshold: Optional[float] = Field(None, ge=0, le=1)
    false_positive_threshold: Optional[float] = Field(None, ge=0, le=1)
    false_negative_threshold: Optional[float] = Field(None, ge=0, le=1)


class StrategyConfigResponse(BaseModel):
    """策略配置响应"""
    strategy_type: int
    confidence_threshold: float
    false_positive_threshold: Optional[float]
    false_negative_threshold: Optional[float]
    updated_at: datetime


# ==================== 智能运维增强版 Schemas ====================

# --- 模型注册中心 ---

class ModelVersionResponse(BaseModel):
    """模型版本信息"""
    id: int
    model_type: str
    node_type: str
    node_id: str
    version: str
    status: str
    trained_at: Optional[str] = None
    trained_by: Optional[str] = None
    data_start: Optional[str] = None
    data_end: Optional[str] = None
    sample_count: Optional[int] = None
    training_params: Optional[Dict[str, Any]] = None
    metrics: Optional[Dict[str, float]] = None
    file_path: Optional[str] = None
    file_hash: Optional[str] = None
    baseline_stats: Optional[Dict[str, Any]] = None
    notes: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class ModelActivateRequest(BaseModel):
    """激活/切换模型版本请求"""
    version_id: int = Field(..., description="要激活的模型版本ID")


class ModelRollbackRequest(BaseModel):
    """模型回退请求"""
    model_type: str = Field(..., description="模型类型: bolt/flange")
    node_id: str = Field(..., description="节点ID")
    target_version_id: Optional[int] = Field(None, description="目标版本ID")
    target_version: Optional[str] = Field(None, description="目标版本号 e.g. v1.0.2")


class ModelStatusUpdateRequest(BaseModel):
    """更新模型版本状态请求"""
    version_id: int
    new_status: str = Field(..., description="experiment/candidate/active/rolled_back/archived")
    notes: Optional[str] = None


class TrainingResponseEnhanced(TrainingResponse):
    """训练响应（含模型版本信息）"""
    model_version: Optional[Dict[str, Any]] = None


# --- 数据漂移监控 ---

class DriftAnalysisRequest(BaseModel):
    """手动触发漂移分析请求"""
    node_type: str = Field(..., description="bolt/flange")
    node_id: str
    window_days: int = Field(default=7, ge=1, le=90)


class DriftAnalysisResponse(BaseModel):
    """漂移分析结果"""
    id: Optional[int] = None
    node_type: str
    node_id: str
    window: str
    drift_level: str
    input_drift_score: float
    output_drift_score: float
    current_stats: Optional[Dict[str, Any]] = None
    baseline_stats: Optional[Dict[str, Any]] = None
    input_detail: Optional[Dict[str, Any]] = None
    output_detail: Optional[Dict[str, Any]] = None
    triggered_retrain: bool = False
    retrain_task_id: Optional[int] = None
    summary: Optional[str] = None
    analyzed_at: Optional[str] = None


# --- 重训任务 ---

class RetrainTaskResponse(BaseModel):
    """重训任务"""
    id: int
    model_type: str
    node_type: str
    node_id: str
    trigger_source: str
    reason: Optional[str] = None
    status: str
    priority: int
    params: Optional[Dict[str, Any]] = None
    result_model_version_id: Optional[int] = None
    created_by: Optional[str] = None
    created_at: Optional[str] = None
    completed_at: Optional[str] = None
    result_message: Optional[str] = None


class RetrainTaskUpdateRequest(BaseModel):
    """更新重训任务状态"""
    task_id: int
    status: str = Field(..., description="pending/processing/done/failed/cancelled")
    result_message: Optional[str] = None
    result_model_version_id: Optional[int] = None


class RetrainTaskCreateRequest(BaseModel):
    """手动创建重训任务"""
    model_type: str
    node_id: str
    reason: Optional[str] = None
    priority: int = Field(default=5, ge=1, le=10)
    params: Optional[Dict[str, Any]] = None


# --- 告警复核闭环 ---

class ReviewTaskResponse(BaseModel):
    """复核任务"""
    id: int
    prediction_id: Optional[int] = None
    node_type: str
    node_id: str
    predict_time: Optional[str] = None
    predict_status: Optional[str] = None
    status_code: Optional[int] = None
    confidence: Optional[float] = None
    risk_score: Optional[float] = None
    diagnosis: Optional[str] = None
    recommendation: Optional[str] = None
    model_version_id: Optional[int] = None
    review_status: str
    review_status_label: Optional[str] = None
    reviewer: Optional[str] = None
    review_time: Optional[str] = None
    conclusion: Optional[str] = None
    site_note: Optional[str] = None
    ground_truth_label: Optional[str] = None
    is_high_value: bool = False
    diagnostic_report_id: Optional[int] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    closed_at: Optional[str] = None


class ReviewTransitionRequest(BaseModel):
    """复核任务状态流转"""
    task_id: int
    to_status: str = Field(..., description="accepted/checking/confirmed_anomaly/"
                                             "confirmed_false/repair_done/closed")
    reviewer: Optional[str] = None
    site_note: Optional[str] = None


class ReviewConclusionRequest(BaseModel):
    """提交复核结论"""
    task_id: int
    ground_truth_label: str = Field(..., description="true_anomaly/false_alarm/missed/severe/normal")
    conclusion: str
    reviewer: Optional[str] = None
    site_note: Optional[str] = None
    is_high_value: Optional[bool] = None


class MissedReportRequest(BaseModel):
    """人工补录漏报请求"""
    node_type: str = Field(..., description="bolt/flange")
    node_id: str = Field(..., description="节点ID（支持字符串ID）")
    detect_time: Optional[datetime] = Field(None, description="现场发现异常的时间")
    description: Optional[str] = Field(None, description="异常描述")
    actual_status_code: int = Field(default=2, ge=2, le=4, description="实际异常等级: 2=检查级,3=紧急级,4=故障")
    reporter: Optional[str] = Field(None, description="报告人")
    model_version_id: Optional[int] = Field(None, description="关联模型版本ID")


class ReviewListRequest(BaseModel):
    """复核任务列表查询"""
    node_type: Optional[str] = None
    node_id: Optional[str] = None
    review_status: Optional[str] = None
    ground_truth_label: Optional[str] = None
    limit: int = Field(default=100, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class ReviewStatsResponse(BaseModel):
    """复核统计"""
    total: int
    by_status: Dict[str, int]
    by_label: Dict[str, int]
    high_value_count: int


# --- 诊断报告 ---

class DiagnosticReportResponse(BaseModel):
    """诊断报告"""
    id: Optional[int] = None
    node_type: str
    node_id: str
    prediction_id: Optional[int] = None
    review_task_id: Optional[int] = None
    status_code: Optional[int] = None
    structured_result: Optional[Dict[str, Any]] = None
    text_summary: Optional[str] = None
    evidence: Optional[List[Dict[str, Any]]] = None
    generated_at: Optional[str] = None
    model_version_id: Optional[int] = None


class DiagnosticGenerateRequest(BaseModel):
    """手动生成诊断报告"""
    node_type: str = Field(..., description="bolt/flange")
    node_id: str
    status_code: int = Field(default=2, ge=0, le=4)
    confidence: float = Field(default=0.8, ge=0, le=1)
    risk_score: float = Field(default=5.0, ge=0, le=10)
    risk_level: str = "中"
    diagnosis: Optional[str] = None
    recommendations: Optional[List[str]] = None
    data: Optional[List[List[Any]]] = Field(
        None, description="螺栓: [[time,value],...]; 法兰面: [[[time,value],...],...]"
    )
