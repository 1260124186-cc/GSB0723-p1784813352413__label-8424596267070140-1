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
        螺栓id: 螺栓唯一标识
        data: 预紧力时序数据 [[时间, 预紧力], ...]
    """
    螺栓id: str = Field(..., description="螺栓唯一标识", alias="bolt_id")
    data: List[List[Any]] = Field(
        ...,
        description="预紧力时序数据，每个元素为[时间字符串, 预紧力值]",
        min_length=1
    )

    class Config:
        populate_by_name = True
        json_schema_extra = {
            "example": {
                "螺栓id": "B001",
                "data": [
                    ["20250201 00:00:00", 400.00],
                    ["20250201 00:01:00", 401.50],
                    ["20250201 00:02:00", 399.80]
                ]
            }
        }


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
        model_id: 本次预测实际使用的模型标识（增强版）
        model_version: 本次预测实际使用的模型版本（增强版）
        diagnosis_summary: 面向人的动态诊断文本摘要（增强版）
        diagnosis_report: 结构化诊断证据（增强版）
        prediction_id: 预测入库记录ID（增强版，可用于追溯）
        review_task_id: 高等级结果自动创建的复核任务ID（增强版）
    """
    model_config = {"protected_namespaces": ()}

    bolt_id: str
    status: str
    status_code: int
    confidence: float
    risk_score: float
    risk_level: str
    diagnosis: str
    recommendations: List[str]
    prediction_time: datetime
    model_id: Optional[str] = None
    model_version: Optional[str] = None
    diagnosis_summary: Optional[str] = None
    diagnosis_report: Optional[Dict[str, Any]] = None
    prediction_id: Optional[int] = None
    review_task_id: Optional[int] = None


# ==================== 法兰面预测 ====================

class FlangePredictionRequest(BaseModel):
    """
    法兰面预测请求

    Attributes:
        法兰面id: 法兰面唯一标识
        data: 多螺栓预紧力时序数据
    """
    法兰面id: str = Field(..., description="法兰面唯一标识", alias="flange_id")
    data: List[List[List[Any]]] = Field(
        ...,
        description="多螺栓预紧力数据，三维数组[螺栓][时间点][时间,预紧力]"
    )

    class Config:
        populate_by_name = True
        json_schema_extra = {
            "example": {
                "法兰面id": "F001",
                "data": [
                    [["20250201 00:00:00", 605], ["20250201 00:01:00", 509]],
                    [["20250201 00:00:00", 598], ["20250201 00:01:00", 594]]
                ]
            }
        }


class FlangePredictionResponse(BaseModel):
    """法兰面预测响应"""
    model_config = {"protected_namespaces": ()}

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
    model_id: Optional[str] = None
    model_version: Optional[str] = None
    diagnosis_summary: Optional[str] = None
    diagnosis_report: Optional[Dict[str, Any]] = None
    prediction_id: Optional[int] = None
    review_task_id: Optional[int] = None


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


# ============================================================
# 智能运维增强版 Schemas
# ============================================================

# -------------------- 模型注册中心 --------------------

class ModelVersionInfo(BaseModel):
    """模型版本信息"""
    model_config = {"protected_namespaces": ()}

    id: Optional[int] = None
    model_id: str
    model_type: Optional[str] = None
    node_type: Optional[str] = None
    node_id: Optional[str] = None
    version: Optional[str] = None
    stage: Optional[str] = None
    trained_at: Optional[str] = None
    data_start: Optional[str] = None
    data_end: Optional[str] = None
    sample_count: Optional[int] = None
    train_params: Optional[Dict[str, Any]] = None
    metrics: Optional[Dict[str, Any]] = None
    baseline_stats: Optional[Dict[str, Any]] = None
    file_path: Optional[str] = None
    status: Optional[str] = None
    description: Optional[str] = None


class ModelVersionListResponse(BaseModel):
    """模型版本列表响应"""
    model_config = {"protected_namespaces": ()}

    model_type: str
    node_id: str
    active_version: Optional[str] = None
    versions: List[ModelVersionInfo]


class SetActiveVersionRequest(BaseModel):
    """切换/回退生效版本请求"""
    model_config = {"protected_namespaces": ()}

    model_type: str = Field(..., description="模型类型: bolt/flange")
    node_id: str = Field(..., description="节点ID")
    version: str = Field(..., description="目标版本号，如 v1.0.2")
    restore_file: bool = Field(default=True, description="是否同步恢复模型文件")


class UpdateStageRequest(BaseModel):
    """更新版本阶段请求"""
    model_config = {"protected_namespaces": ()}

    model_type: str
    node_id: str
    version: str
    stage: str = Field(..., description="experiment/candidate/production/archived/rolled_back")


# -------------------- 数据漂移监控 --------------------

class DriftAnalyzeRequest(BaseModel):
    """漂移分析请求"""
    node_type: str = Field(..., description="节点类型: 螺栓/法兰面 或 bolt/flange")
    node_id: str = Field(..., description="节点ID")


class DriftAnalyzeResponse(BaseModel):
    """漂移分析响应"""
    node_type: str
    node_id: str
    baseline_available: bool
    overall_drift_level: str
    overall_drift_score: float
    need_retrain: bool
    windows: Dict[str, Any]
    output_drift: Dict[str, Any]
    analyzed_at: Optional[str] = None
    report_id: Optional[int] = None


# -------------------- 告警复核闭环 --------------------

class ReviewSubmitRequest(BaseModel):
    """提交复核结论请求"""
    target_status: str = Field(
        ...,
        description="目标状态: acknowledged/inspecting/confirmed_anomaly/"
                    "confirmed_false_alarm/repaired/closed"
    )
    reviewer: str = Field(..., description="复核人")
    conclusion: Optional[str] = Field(
        None, description="复核结论: true_positive/false_positive/escalated")
    field_note: Optional[str] = Field(None, description="现场备注")
    label_feedback: Optional[str] = Field(None, description="回流标签（如真实等级）")


class ReviewTaskInfo(BaseModel):
    """复核任务信息"""
    id: int
    prediction_id: Optional[int] = None
    node_type: Optional[str] = None
    node_id: Optional[str] = None
    prediction_time: Optional[str] = None
    pw_type: Optional[str] = None
    confidence: Optional[float] = None
    risk_score: Optional[float] = None
    diagnosis: Optional[str] = None
    rec_measures: Optional[str] = None
    status: Optional[str] = None
    status_cn: Optional[str] = None
    reviewer: Optional[str] = None
    reviewed_at: Optional[str] = None
    conclusion: Optional[str] = None
    field_note: Optional[str] = None
    label_feedback: Optional[str] = None
    create_time: Optional[str] = None


# -------------------- 诊断报告 --------------------

class DiagnosisReportResponse(BaseModel):
    """诊断报告响应"""
    node_type: str
    node_id: str
    status: str
    status_code: int
    summary_text: str
    evidence: Dict[str, Any]
    generated_at: Optional[str] = None
