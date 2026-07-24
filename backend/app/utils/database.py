"""
数据库连接模块

负责管理MySQL数据库连接，使用SQLAlchemy作为ORM框架。

主要功能:
1. 数据库连接池管理
2. 会话管理
3. 数据表模型定义
4. 常用查询方法

使用示例:
    from app.utils.database import get_db, BoltData

    with get_db() as db:
        data = db.query(BoltData).limit(100).all()
"""

from contextlib import contextmanager
from datetime import datetime
from typing import Generator, Optional, List
import os

from sqlalchemy import create_engine, Column, BigInteger, Integer, String, Float, DateTime, Index, Text, Boolean, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from loguru import logger

from app.utils.config import config

# SQLite自增主键需要INTEGER类型，MySQL两者皆可；同时暴露Integer供普通整型列使用
PKType = Integer

# 创建基类
Base = declarative_base()


class BoltData(Base):
    """
    螺栓预紧力数据表模型

    对应数据库表: sc_bolt_data
    存储采集的螺栓预紧力原始数据

    Attributes:
        id: 主键，自增长
        sensor_id: 通道ID/螺栓ID
        collector_id: 采集器ID
        splitter_num: 分线器ID
        position: 安装位置
        ptf: 预紧力值
        create_time: 创建时间
    """
    __tablename__ = 'sc_bolt_data'

    id = Column(PKType, primary_key=True, autoincrement=True)
    sensor_id = Column(BigInteger, nullable=False, comment='通道ID/螺栓ID')
    collector_id = Column(BigInteger, comment='采集器ID')
    splitter_num = Column(BigInteger, comment='分线器ID')
    position = Column(String(200), comment='安装位置')
    ptf = Column(Float, comment='预紧力')
    create_time = Column(DateTime, default=datetime.now, comment='创建时间')

    # 索引
    __table_args__ = (
        Index('idx_sensor_time', 'sensor_id', 'create_time'),
    )

    @property
    def flange_id(self) -> str:
        """
        获取法兰面ID

        法兰面ID由采集器ID、分线器ID和安装位置拼接而成

        Returns:
            str: 法兰面ID
        """
        return f"{self.collector_id}-{self.splitter_num}-{self.position}"


class AbnormalPrediction(Base):
    """
    异常预测结果表模型

    对应数据库表: sci_abnormal_prediction
    存储模型预测的异常结果

    Attributes:
        id: 主键，自增长
        bolt_id: 螺栓编码
        flm_id: 法兰面组编码
        node_type: 节点类型（螺栓/法兰面）
        year_month: 年月
        pw_type: 预警预测类型
        begin_time: 预计发生起始时间
        end_time: 预计发生结束时间
        confidence: 预测置信度
        rec_measures: 推荐措施
        recent_time: 状态时间
        create_time: 创建时间
    """
    __tablename__ = 'sci_abnormal_prediction'

    id = Column(PKType, primary_key=True, autoincrement=True)
    bolt_id = Column(BigInteger, comment='螺栓编码')
    flm_id = Column(String(100), comment='法兰面组编码')
    node_type = Column(String(6), comment='节点类型')
    year_month = Column(String(6), comment='年月')
    pw_type = Column(String(10), comment='预警预测类型')
    begin_time = Column(DateTime, comment='预计发生起始时间')
    end_time = Column(DateTime, comment='预计发生结束时间')
    confidence = Column(Float, comment='预测置信度')
    rec_measures = Column(String(1000), comment='推荐措施')
    recent_time = Column(DateTime, comment='状态时间')
    create_time = Column(DateTime, default=datetime.now, comment='创建时间')

    # 索引
    __table_args__ = (
        Index('idx_node_type', 'node_type'),
        Index('idx_bolt_id', 'bolt_id'),
        Index('idx_flm_id', 'flm_id'),
    )


class MonthPrediction(Base):
    """
    月度预测结果表模型

    对应数据库表: ci_month_prediction_details
    存储未来30天的预测结果

    Attributes:
        与AbnormalPrediction相同
    """
    __tablename__ = 'ci_month_prediction_details'

    id = Column(PKType, primary_key=True, autoincrement=True)
    bolt_id = Column(BigInteger, comment='螺栓编码')
    flm_id = Column(String(100), comment='法兰面组编码')
    node_type = Column(String(6), comment='节点类型')
    year_month = Column(String(6), comment='年月')
    pw_type = Column(String(10), comment='预警预测类型')
    begin_time = Column(DateTime, comment='预计发生起始时间')
    end_time = Column(DateTime, comment='预计发生结束时间')
    confidence = Column(Float, comment='预测置信度')
    rec_measures = Column(String(1000), comment='推荐措施')
    create_time = Column(DateTime, default=datetime.now, comment='创建时间')


class ModelRegistry(Base):
    """
    模型注册中心表模型

    对应数据库表: sc_model_registry
    登记每次训练完成的模型版本信息

    Attributes:
        id: 主键
        model_type: 模型类型 (bolt/flange)
        node_type: 节点类型
        node_id: 节点ID
        version: 版本号
        status: 状态 (experiment/candidate/active/rolled_back)
        trained_at: 训练时间
        train_start_time: 训练数据开始时间
        train_end_time: 训练数据结束时间
        sample_count: 样本量
        training_params: 训练参数JSON
        metrics: 评估指标JSON
        baseline_stats: 训练数据基线统计JSON
        file_path: 模型文件路径
        file_hash: 文件哈希
        trained_by: 训练触发方 (manual/scheduled/retrain)
        description: 描述
        is_current: 是否为当前生效版本
        created_at: 创建时间
        updated_at: 更新时间
    """
    __tablename__ = 'sc_model_registry'

    id = Column(PKType, primary_key=True, autoincrement=True)
    model_type = Column(String(20), nullable=False, comment='模型类型: bolt/flange')
    node_type = Column(String(20), nullable=False, comment='节点类型: bolt/flange')
    node_id = Column(String(100), nullable=False, comment='节点ID')
    version = Column(String(50), nullable=False, comment='版本号')
    status = Column(String(20), nullable=False, default='experiment', comment='状态: experiment/candidate/active/rolled_back')
    trained_at = Column(DateTime, default=datetime.now, comment='训练完成时间')
    train_start_time = Column(DateTime, comment='训练数据开始时间')
    train_end_time = Column(DateTime, comment='训练数据结束时间')
    sample_count = Column(Integer, comment='样本量')
    training_params = Column(Text, comment='训练参数JSON')
    metrics = Column(Text, comment='评估指标JSON')
    baseline_stats = Column(Text, comment='训练数据基线统计JSON')
    file_path = Column(String(500), comment='模型文件路径')
    file_hash = Column(String(64), comment='文件哈希')
    trained_by = Column(String(50), default='manual', comment='训练触发方: manual/scheduled/retrain')
    description = Column(String(500), comment='版本描述')
    is_current = Column(Boolean, default=False, comment='是否为当前生效版本')
    created_at = Column(DateTime, default=datetime.now, comment='创建时间')
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now, comment='更新时间')

    __table_args__ = (
        Index('idx_model_node', 'model_type', 'node_id'),
        Index('idx_status', 'status'),
        Index('idx_current', 'is_current'),
        Index('idx_trained_at', 'trained_at'),
    )


class DriftMonitor(Base):
    """
    数据漂移监控表模型

    对应数据库表: sc_drift_monitor
    定期统计的数据特征和漂移分析结果

    Attributes:
        id: 主键
        node_type: 节点类型
        node_id: 节点ID
        window_days: 统计窗口天数 (1/7/30)
        stats_time: 统计时间
        feature_stats: 输入特征统计JSON
        prediction_stats: 预测输出统计JSON
        drift_score: 漂移分数 0-1
        drift_level: 漂移等级 (none/mild/moderate/severe)
        drift_details: 漂移详情JSON
        baseline_version: 对比的基线模型版本
        triggered_retrain: 是否触发了重训任务
        created_at: 创建时间
    """
    __tablename__ = 'sc_drift_monitor'

    id = Column(PKType, primary_key=True, autoincrement=True)
    node_type = Column(String(20), nullable=False, comment='节点类型')
    node_id = Column(String(100), nullable=False, comment='节点ID')
    window_days = Column(Integer, nullable=False, comment='统计窗口天数')
    stats_time = Column(DateTime, nullable=False, comment='统计时间')
    feature_stats = Column(Text, comment='输入特征统计JSON')
    prediction_stats = Column(Text, comment='预测输出统计JSON')
    drift_score = Column(Float, comment='漂移分数 0-1')
    drift_level = Column(String(20), comment='漂移等级: none/mild/moderate/severe')
    drift_details = Column(Text, comment='漂移详情JSON')
    baseline_version = Column(String(50), comment='对比的基线模型版本')
    triggered_retrain = Column(Boolean, default=False, comment='是否触发重训')
    created_at = Column(DateTime, default=datetime.now, comment='创建时间')

    __table_args__ = (
        Index('idx_drift_node', 'node_type', 'node_id'),
        Index('idx_drift_level', 'drift_level'),
        Index('idx_stats_time', 'stats_time'),
    )


class ReviewTask(Base):
    """
    告警复核任务表模型

    对应数据库表: sc_review_tasks
    高等级预警产生后的复核闭环任务

    Attributes:
        id: 主键
        task_no: 任务编号
        node_type: 节点类型
        node_id: 节点ID
        prediction_id: 关联的预测记录ID
        prediction_time: 预测时间
        predicted_status: 预测状态
        predicted_status_code: 预测状态码
        confidence: 置信度
        risk_score: 风险分数
        diagnosis_summary: 诊断摘要
        suggested_action: 建议动作
        model_version: 使用的模型版本
        status: 处理状态
        assignee: 复核人
        accepted_at: 受理时间
        reviewed_at: 复核时间
        review_conclusion: 复核结论 (true_anomaly/false_positive/missed/severe)
        on_site_note: 现场备注
        maintenance_completed: 是否完成维修
        completed_at: 完成时间
        data_label: 数据标签 (用于模型回流)
        feedback_text: 反馈文本
        created_at: 创建时间
        updated_at: 更新时间
    """
    __tablename__ = 'sc_review_tasks'

    id = Column(PKType, primary_key=True, autoincrement=True)
    task_no = Column(String(50), unique=True, nullable=False, comment='任务编号')
    node_type = Column(String(20), nullable=False, comment='节点类型')
    node_id = Column(String(100), nullable=False, comment='节点ID')
    prediction_id = Column(PKType, comment='关联预测记录ID')
    prediction_time = Column(DateTime, comment='预测时间')
    predicted_status = Column(String(20), comment='预测状态')
    predicted_status_code = Column(Integer, comment='预测状态码')
    confidence = Column(Float, comment='置信度')
    risk_score = Column(Float, comment='风险分数')
    diagnosis_summary = Column(Text, comment='诊断摘要')
    suggested_action = Column(String(500), comment='建议动作')
    model_version = Column(String(50), comment='使用的模型版本')
    status = Column(String(30), nullable=False, default='pending', comment='处理状态: pending/accepted/on_site_inspection/confirmed_anomaly/confirmed_false_positive/maintenance_completed/closed')
    assignee = Column(String(50), comment='复核人')
    accepted_at = Column(DateTime, comment='受理时间')
    reviewed_at = Column(DateTime, comment='复核时间')
    review_conclusion = Column(String(30), comment='复核结论: true_anomaly/false_positive/missed/severe')
    on_site_note = Column(Text, comment='现场备注')
    maintenance_completed = Column(Boolean, default=False, comment='是否完成维修')
    completed_at = Column(DateTime, comment='完成时间')
    data_label = Column(String(50), comment='数据标签用于回流')
    feedback_text = Column(Text, comment='反馈文本')
    created_at = Column(DateTime, default=datetime.now, comment='创建时间')
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now, comment='更新时间')

    __table_args__ = (
        Index('idx_review_node', 'node_type', 'node_id'),
        Index('idx_review_status', 'status'),
        Index('idx_review_conclusion', 'review_conclusion'),
        Index('idx_prediction_time', 'prediction_time'),
    )


class PredictionRecord(Base):
    """
    预测调用记录表模型

    对应数据库表: sc_prediction_records
    记录每次预测调用使用的模型版本等详细信息

    Attributes:
        id: 主键
        node_type: 节点类型
        node_id: 节点ID
        prediction_time: 预测时间
        model_version_id: 使用的模型版本ID
        model_version: 模型版本号
        status_code: 预测状态码
        status: 预测状态
        confidence: 置信度
        risk_score: 风险分数
        input_data_hash: 输入数据哈希
        input_data_summary: 输入数据摘要
        prediction_detail: 预测详情JSON
        review_task_id: 关联复核任务ID
        created_at: 创建时间
    """
    __tablename__ = 'sc_prediction_records'

    id = Column(PKType, primary_key=True, autoincrement=True)
    node_type = Column(String(20), nullable=False, comment='节点类型')
    node_id = Column(String(100), nullable=False, comment='节点ID')
    prediction_time = Column(DateTime, default=datetime.now, comment='预测时间')
    model_version_id = Column(PKType, comment='使用的模型版本ID')
    model_version = Column(String(50), comment='模型版本号')
    status_code = Column(Integer, comment='预测状态码')
    status = Column(String(20), comment='预测状态')
    confidence = Column(Float, comment='置信度')
    risk_score = Column(Float, comment='风险分数')
    input_data_hash = Column(String(64), comment='输入数据哈希')
    input_data_summary = Column(Text, comment='输入数据摘要JSON')
    prediction_detail = Column(Text, comment='预测详情JSON')
    review_task_id = Column(PKType, comment='关联复核任务ID')
    created_at = Column(DateTime, default=datetime.now, comment='创建时间')

    __table_args__ = (
        Index('idx_record_node', 'node_type', 'node_id'),
        Index('idx_record_time', 'prediction_time'),
        Index('idx_model_version', 'model_version'),
    )


class RetrainingTask(Base):
    """
    重训任务表模型

    对应数据库表: sc_retraining_tasks
    漂移触发或手动创建的模型重训任务

    Attributes:
        id: 主键
        task_no: 任务编号
        model_type: 模型类型
        node_id: 节点ID
        trigger_reason: 触发原因 (drift/manual/scheduled)
        drift_report_id: 关联漂移报告ID
        status: 任务状态 (pending/running/completed/failed)
        priority: 优先级 (high/medium/low)
        assigned_to: 指派给
        new_model_version: 新模型版本号
        result_metrics: 重训结果指标
        error_message: 错误信息
        created_at: 创建时间
        started_at: 开始时间
        completed_at: 完成时间
    """
    __tablename__ = 'sc_retraining_tasks'

    id = Column(PKType, primary_key=True, autoincrement=True)
    task_no = Column(String(50), unique=True, nullable=False, comment='任务编号')
    model_type = Column(String(20), nullable=False, comment='模型类型')
    node_id = Column(String(100), nullable=False, comment='节点ID')
    trigger_reason = Column(String(30), comment='触发原因: drift/manual/scheduled')
    drift_report_id = Column(PKType, comment='关联漂移报告ID')
    status = Column(String(20), nullable=False, default='pending', comment='状态: pending/running/completed/failed')
    priority = Column(String(10), default='medium', comment='优先级: high/medium/low')
    assigned_to = Column(String(50), comment='指派给')
    new_model_version = Column(String(50), comment='新模型版本号')
    result_metrics = Column(Text, comment='重训结果指标JSON')
    error_message = Column(Text, comment='错误信息')
    created_at = Column(DateTime, default=datetime.now, comment='创建时间')
    started_at = Column(DateTime, comment='开始时间')
    completed_at = Column(DateTime, comment='完成时间')

    __table_args__ = (
        Index('idx_retrain_status', 'status'),
        Index('idx_retrain_node', 'model_type', 'node_id'),
        Index('idx_created', 'created_at'),
    )


class DiagnosticReport(Base):
    """
    诊断报告表模型

    对应数据库表: sc_diagnostic_reports
    存储生成的诊断报告

    Attributes:
        id: 主键
        node_type: 节点类型
        node_id: 节点ID
        prediction_id: 关联预测记录ID
        report_type: 报告类型 (bolt/flange)
        structured_result: 结构化诊断结果JSON
        text_summary: 文本摘要
        evidence_points: 关键证据点JSON
        generated_at: 生成时间
        model_version: 使用的模型版本
    """
    __tablename__ = 'sc_diagnostic_reports'

    id = Column(PKType, primary_key=True, autoincrement=True)
    node_type = Column(String(20), nullable=False, comment='节点类型')
    node_id = Column(String(100), nullable=False, comment='节点ID')
    prediction_id = Column(PKType, comment='关联预测记录ID')
    report_type = Column(String(20), nullable=False, comment='报告类型: bolt/flange')
    structured_result = Column(Text, comment='结构化诊断结果JSON')
    text_summary = Column(Text, comment='文本摘要')
    evidence_points = Column(Text, comment='关键证据点JSON')
    generated_at = Column(DateTime, default=datetime.now, comment='生成时间')
    model_version = Column(String(50), comment='使用的模型版本')

    __table_args__ = (
        Index('idx_report_node', 'node_type', 'node_id'),
        Index('idx_generated', 'generated_at'),
    )


class DatabaseManager:
    """
    数据库管理器类

    单例模式实现，管理数据库连接池和会话。
    支持延迟初始化，数据库不可用时不会阻止应用启动。

    Attributes:
        _instance: 单例实例
        _engine: SQLAlchemy引擎
        _session_factory: 会话工厂
        _is_connected: 数据库是否已连接
    """

    _instance: Optional['DatabaseManager'] = None

    def __new__(cls) -> 'DatabaseManager':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
            cls._instance._is_connected = False
            cls._instance._engine = None
            cls._instance._session_factory = None
        return cls._instance

    def __init__(self):
        if getattr(self, '_initialized', False):
            return
        self._initialized = True
        # 延迟初始化，不在导入时连接数据库

    def _init_engine(self) -> bool:
        """
        初始化数据库引擎

        支持MySQL和SQLite（内存模式用于测试）。
        设置环境变量 USE_SQLITE=1 或 DB_TYPE=sqlite 可启用SQLite模式。

        Returns:
            bool: 是否连接成功
        """
        if self._is_connected:
            return True

        try:
            use_sqlite = os.environ.get('USE_SQLITE', '0') == '1' or os.environ.get('DB_TYPE', '') == 'sqlite'

            if use_sqlite:
                db_path = os.environ.get('SQLITE_PATH', ':memory:')
                url = f"sqlite:///{db_path}"
                self._engine = create_engine(
                    url,
                    echo=False,
                    connect_args={'check_same_thread': False}
                )
                logger.info(f"使用SQLite数据库: {db_path}")
            else:
                db_config = config.get('database', {})

                url = (
                    f"mysql+pymysql://{db_config.get('user', 'root')}:"
                    f"{db_config.get('password', '')}@"
                    f"{db_config.get('host', '127.0.0.1')}:"
                    f"{db_config.get('port', 3306)}/"
                    f"{db_config.get('database', 'bolt_preload')}?"
                    f"charset={db_config.get('charset', 'utf8mb4')}"
                )

                self._engine = create_engine(
                    url,
                    pool_size=db_config.get('pool_size', 5),
                    max_overflow=db_config.get('max_overflow', 10),
                    pool_recycle=3600,
                    pool_pre_ping=True,
                    pool_timeout=5,
                    connect_args={'connect_timeout': 5},
                    echo=False
                )

            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))

            self._session_factory = sessionmaker(bind=self._engine)
            self._is_connected = True
            logger.info("数据库连接初始化成功")
            return True

        except Exception as e:
            logger.warning(f"数据库连接失败（服务将继续运行）: {e}")
            self._is_connected = False
            return False

    def get_session(self) -> Optional[Session]:
        """
        获取数据库会话

        Returns:
            Session: SQLAlchemy会话对象，如果数据库不可用返回None
        """
        if not self._is_connected:
            self._init_engine()

        if self._session_factory is None:
            return None
        return self._session_factory()

    def is_connected(self) -> bool:
        """检查数据库是否已连接"""
        return self._is_connected

    def create_tables(self) -> None:
        """
        创建所有数据表
        """
        if not self._is_connected:
            self._init_engine()

        if self._engine is not None:
            Base.metadata.create_all(self._engine)
            logger.info("数据表创建成功")
        else:
            logger.warning("数据库未连接，跳过表创建")

    def close(self) -> None:
        """
        关闭数据库连接
        """
        if self._engine is not None:
            self._engine.dispose()
            self._is_connected = False
            logger.info("数据库连接已关闭")

    @classmethod
    def _reset_for_testing(cls) -> None:
        """
        重置单例（仅用于测试）
        """
        if cls._instance is not None:
            try:
                if cls._instance._engine is not None:
                    cls._instance._engine.dispose()
            except Exception:
                pass
        cls._instance = None


# 全局数据库管理器（延迟初始化）
db_manager = DatabaseManager()


@contextmanager
def get_db() -> Generator[Optional[Session], None, None]:
    """
    获取数据库会话的上下文管理器

    自动处理会话的提交和回滚。
    如果数据库不可用，yield None。

    Yields:
        Session: 数据库会话，如果不可用则为None

    Example:
        with get_db() as db:
            if db is not None:
                data = db.query(BoltData).all()
    """
    session = db_manager.get_session()
    if session is None:
        yield None
        return

    try:
        yield session
        session.commit()
    except Exception as e:
        session.rollback()
        logger.error(f"数据库操作错误: {e}")
        raise
    finally:
        session.close()


def get_bolt_recent_data(sensor_id: int, limit: int = 100) -> List[BoltData]:
    """
    获取螺栓最近的预紧力数据

    Args:
        sensor_id: 螺栓/传感器ID
        limit: 获取记录数量，默认100

    Returns:
        List[BoltData]: 预紧力数据列表
    """
    with get_db() as db:
        return db.query(BoltData).filter(
            BoltData.sensor_id == sensor_id
        ).order_by(
            BoltData.create_time.desc()
        ).limit(limit).all()


def get_flange_recent_data(flange_id: str, limit_per_bolt: int = 200) -> List[BoltData]:
    """
    获取法兰面所有螺栓最近的预紧力数据

    Args:
        flange_id: 法兰面ID (格式: collector_id-splitter_num-position)
        limit_per_bolt: 每个螺栓获取的记录数量，默认200

    Returns:
        List[BoltData]: 预紧力数据列表
    """
    parts = flange_id.split('-')
    if len(parts) < 3:
        raise ValueError(f"无效的法兰面ID格式: {flange_id}")

    collector_id = int(parts[0])
    splitter_num = int(parts[1])
    position = '-'.join(parts[2:])

    with get_db() as db:
        # 使用子查询获取每个螺栓的最近数据
        from sqlalchemy import text

        query = text("""
            SELECT id, sensor_id, collector_id, splitter_num, position, ptf, create_time
            FROM (
                SELECT *,
                    @rn := IF(@sensor_id = sensor_id, @rn + 1, 1) as rn,
                    @sensor_id := sensor_id
                FROM (
                    SELECT id, sensor_id, collector_id, splitter_num, position, ptf, create_time
                    FROM sc_bolt_data
                    WHERE collector_id = :collector_id
                        AND splitter_num = :splitter_num
                        AND position = :position
                    ORDER BY sensor_id, create_time DESC
                ) sorted,
                (SELECT @rn := 0, @sensor_id := NULL) vars
            ) ranked
            WHERE rn <= :limit_per_bolt
            ORDER BY sensor_id, create_time DESC
        """)

        result = db.execute(query, {
            'collector_id': collector_id,
            'splitter_num': splitter_num,
            'position': position,
            'limit_per_bolt': limit_per_bolt
        })

        return result.fetchall()
