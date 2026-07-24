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

from sqlalchemy import (
    create_engine, Column, BigInteger, Integer, String, Float, DateTime,
    Text, Index
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from loguru import logger

from app.utils.config import config

# 创建基类
Base = declarative_base()

# 主键类型：MySQL 使用 BIGINT，SQLite 回退为 INTEGER 以支持自增
# （SQLite 仅对 INTEGER PRIMARY KEY 自增；此写法不改变生产 MySQL 的 DDL）
PKType = BigInteger().with_variant(Integer, 'sqlite')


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
    # 增强版新增：记录本次预测实际使用的模型版本，便于追溯
    model_id = Column(String(100), comment='使用的模型标识')
    model_version = Column(String(20), comment='使用的模型版本号')
    risk_score = Column(Float, comment='风险评分(1-10)')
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


# ============================================================
# 智能运维增强版：模型注册 / 漂移监控 / 复核闭环 相关表
# ============================================================

class ModelRegistry(Base):
    """
    模型注册表模型

    对应数据库表: sci_model_registry
    每次训练完成后登记一条模型版本信息，支持多版本共存与生效版本切换。

    Attributes:
        id: 主键，自增长
        model_id: 模型标识（如 bolt_1001 / flange_123-456-A面）
        model_type: 模型类型（bolt/flange）
        node_type: 节点类型（螺栓/法兰面）
        node_id: 节点ID
        version: 版本号（复用文件版本管理，如 v1.0.3）
        stage: 版本状态（experiment/candidate/production/archived/rolled_back）
        trained_at: 训练时间
        data_start: 训练数据起始时间
        data_end: 训练数据结束时间
        sample_count: 样本量
        train_params: 关键训练参数JSON
        metrics: 主要评估指标JSON
        baseline_stats: 训练时数据基线统计JSON（供漂移监控比较）
        file_path: 模型文件路径
        file_hash: 模型文件哈希
        status: 当前状态（active/inactive）
        description: 版本描述
        create_time: 创建时间
    """
    __tablename__ = 'sci_model_registry'

    id = Column(PKType, primary_key=True, autoincrement=True)
    model_id = Column(String(100), nullable=False, comment='模型标识')
    model_type = Column(String(20), comment='模型类型：bolt/flange')
    node_type = Column(String(6), comment='节点类型：螺栓/法兰面')
    node_id = Column(String(100), comment='节点ID')
    version = Column(String(20), comment='版本号')
    stage = Column(String(20), default='experiment',
                   comment='版本阶段：experiment/candidate/production/archived/rolled_back')
    trained_at = Column(DateTime, comment='训练时间')
    data_start = Column(DateTime, comment='训练数据起始时间')
    data_end = Column(DateTime, comment='训练数据结束时间')
    sample_count = Column(Integer, comment='样本量')
    train_params = Column(Text, comment='关键训练参数JSON')
    metrics = Column(Text, comment='主要评估指标JSON')
    baseline_stats = Column(Text, comment='训练基线统计JSON')
    file_path = Column(String(500), comment='模型文件路径')
    file_hash = Column(String(64), comment='模型文件哈希')
    status = Column(String(10), default='inactive', comment='当前状态：active/inactive')
    description = Column(String(500), comment='版本描述')
    create_time = Column(DateTime, default=datetime.now, comment='创建时间')

    __table_args__ = (
        Index('idx_reg_model', 'model_id'),
        Index('idx_reg_model_ver', 'model_id', 'version'),
        Index('idx_reg_status', 'model_id', 'status'),
    )


class DriftReport(Base):
    """
    数据漂移报告表模型

    对应数据库表: sci_drift_report
    存储定期漂移分析结果，含输入特征漂移与输出分布漂移。

    Attributes:
        id: 主键
        node_type: 节点类型（螺栓/法兰面）
        node_id: 节点ID
        window: 分析窗口（1d/7d/30d）
        drift_level: 漂移分级（none/slight/moderate/severe）
        drift_score: 综合漂移评分（0-1，越大越漂移）
        feature_stats: 当前窗口特征统计JSON
        baseline_stats: 基线特征统计JSON
        output_drift: 输出分布漂移信息JSON
        detail: 分项漂移明细JSON
        need_retrain: 是否触发重训（0/1）
        create_time: 创建时间
    """
    __tablename__ = 'sci_drift_report'

    id = Column(PKType, primary_key=True, autoincrement=True)
    node_type = Column(String(6), comment='节点类型')
    node_id = Column(String(100), comment='节点ID')
    window = Column(String(10), comment='分析窗口：1d/7d/30d')
    drift_level = Column(String(10), comment='漂移分级：none/slight/moderate/severe')
    drift_score = Column(Float, comment='综合漂移评分')
    feature_stats = Column(Text, comment='当前窗口特征统计JSON')
    baseline_stats = Column(Text, comment='基线特征统计JSON')
    output_drift = Column(Text, comment='输出分布漂移JSON')
    detail = Column(Text, comment='分项漂移明细JSON')
    need_retrain = Column(Integer, default=0, comment='是否触发重训：0/1')
    create_time = Column(DateTime, default=datetime.now, comment='创建时间')

    __table_args__ = (
        Index('idx_drift_node', 'node_type', 'node_id'),
        Index('idx_drift_level', 'drift_level'),
        Index('idx_drift_time', 'create_time'),
    )


class RetrainTask(Base):
    """
    重训任务表模型

    对应数据库表: sci_retrain_task
    漂移达到明显程度或复核回流触发时自动生成，供算法组接手。

    Attributes:
        id: 主键
        model_type: 模型类型（bolt/flange）
        node_type: 节点类型
        node_id: 节点ID
        reason: 触发原因（drift/review/manual）
        source_ref: 触发来源引用（如漂移报告ID）
        priority: 优先级（low/medium/high）
        status: 状态（pending/processing/done/ignored）
        detail: 详细信息JSON
        create_time: 创建时间
        update_time: 更新时间
    """
    __tablename__ = 'sci_retrain_task'

    id = Column(PKType, primary_key=True, autoincrement=True)
    model_type = Column(String(20), comment='模型类型：bolt/flange')
    node_type = Column(String(6), comment='节点类型')
    node_id = Column(String(100), comment='节点ID')
    reason = Column(String(20), comment='触发原因：drift/review/manual')
    source_ref = Column(String(100), comment='触发来源引用')
    priority = Column(String(10), default='medium', comment='优先级：low/medium/high')
    status = Column(String(20), default='pending',
                    comment='状态：pending/processing/done/ignored')
    detail = Column(Text, comment='详细信息JSON')
    create_time = Column(DateTime, default=datetime.now, comment='创建时间')
    update_time = Column(DateTime, default=datetime.now, onupdate=datetime.now,
                         comment='更新时间')

    __table_args__ = (
        Index('idx_retrain_status', 'status'),
        Index('idx_retrain_node', 'node_type', 'node_id'),
    )


class ReviewTask(Base):
    """
    告警复核任务表模型

    对应数据库表: sci_review_task
    高等级预测结果（检查级/紧急级/故障）自动生成复核任务，形成闭环。

    Attributes:
        id: 主键
        prediction_id: 关联预测结果ID（sci_abnormal_prediction）
        node_type: 节点类型
        node_id: 节点ID
        prediction_time: 对应预测时间
        pw_type: 预测状态（检查级预警/紧急级预警/故障）
        confidence: 置信度
        risk_score: 风险分数
        diagnosis: 诊断摘要
        rec_measures: 建议动作
        status: 处理状态（见 ReviewStatus）
        reviewer: 复核人
        reviewed_at: 复核时间
        conclusion: 复核结论（true_positive/false_positive/escalated）
        field_note: 现场备注
        label_feedback: 回流标签（供模型迭代，如真实等级）
        create_time: 创建时间
        update_time: 更新时间
    """
    __tablename__ = 'sci_review_task'

    id = Column(PKType, primary_key=True, autoincrement=True)
    prediction_id = Column(BigInteger, comment='关联预测结果ID')
    node_type = Column(String(6), comment='节点类型')
    node_id = Column(String(100), comment='节点ID')
    prediction_time = Column(DateTime, comment='对应预测时间')
    pw_type = Column(String(10), comment='预测状态')
    confidence = Column(Float, comment='置信度')
    risk_score = Column(Float, comment='风险分数')
    diagnosis = Column(Text, comment='诊断摘要')
    rec_measures = Column(String(1000), comment='建议动作')
    status = Column(String(20), default='pending_review', comment='处理状态')
    reviewer = Column(String(50), comment='复核人')
    reviewed_at = Column(DateTime, comment='复核时间')
    conclusion = Column(String(20),
                        comment='复核结论：true_positive/false_positive/escalated')
    field_note = Column(Text, comment='现场备注')
    label_feedback = Column(String(20), comment='回流标签')
    create_time = Column(DateTime, default=datetime.now, comment='创建时间')
    update_time = Column(DateTime, default=datetime.now, onupdate=datetime.now,
                         comment='更新时间')

    __table_args__ = (
        Index('idx_review_status', 'status'),
        Index('idx_review_node', 'node_type', 'node_id'),
        Index('idx_review_conclusion', 'conclusion'),
        Index('idx_review_pred', 'prediction_id'),
    )


class DiagnosisReport(Base):
    """
    诊断报告表模型

    对应数据库表: sci_diagnosis_report
    存储单螺栓/法兰面的结构化诊断证据与面向人的文本摘要。

    Attributes:
        id: 主键
        node_type: 节点类型
        node_id: 节点ID
        prediction_id: 关联预测结果ID
        status: 判定状态
        status_code: 状态码
        summary_text: 面向人的文本摘要
        evidence: 结构化证据JSON
        create_time: 创建时间
    """
    __tablename__ = 'sci_diagnosis_report'

    id = Column(PKType, primary_key=True, autoincrement=True)
    node_type = Column(String(6), comment='节点类型')
    node_id = Column(String(100), comment='节点ID')
    prediction_id = Column(BigInteger, comment='关联预测结果ID')
    status = Column(String(10), comment='判定状态')
    status_code = Column(Integer, comment='状态码')
    summary_text = Column(Text, comment='面向人的文本摘要')
    evidence = Column(Text, comment='结构化证据JSON')
    create_time = Column(DateTime, default=datetime.now, comment='创建时间')

    __table_args__ = (
        Index('idx_diag_node', 'node_type', 'node_id'),
        Index('idx_diag_pred', 'prediction_id'),
        Index('idx_diag_time', 'create_time'),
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

        Returns:
            bool: 是否连接成功
        """
        if self._is_connected:
            return True

        try:
            db_config = config.get('database', {})

            # 构建连接URL，添加超时设置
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
                pool_timeout=5,  # 5秒超时
                connect_args={'connect_timeout': 5},
                echo=False
            )

            # 测试连接
            with self._engine.connect() as conn:
                conn.execute("SELECT 1")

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
