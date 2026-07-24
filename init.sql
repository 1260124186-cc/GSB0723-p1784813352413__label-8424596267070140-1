-- ============================================================
-- 螺栓预紧力机器学习预测系统 - 数据库初始化脚本
-- ============================================================

-- 创建数据库（如果不存在）
CREATE DATABASE IF NOT EXISTS bolt_preload
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE bolt_preload;

-- ============================================================
-- 螺栓预紧力数据表
-- ============================================================
CREATE TABLE IF NOT EXISTS sc_bolt_data (
    id BIGINT PRIMARY KEY AUTO_INCREMENT COMMENT '主键',
    sensor_id BIGINT NOT NULL COMMENT '通道ID/螺栓ID',
    collector_id BIGINT COMMENT '采集器ID',
    splitter_num BIGINT COMMENT '分线器ID',
    position VARCHAR(200) COMMENT '安装位置',
    ptf DOUBLE COMMENT '预紧力',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    INDEX idx_sensor_time (sensor_id, create_time),
    INDEX idx_collector (collector_id, splitter_num, position)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='螺栓预紧力数据表';

-- ============================================================
-- 异常预测结果表
-- ============================================================
CREATE TABLE IF NOT EXISTS sci_abnormal_prediction (
    id BIGINT PRIMARY KEY AUTO_INCREMENT COMMENT '序号主键',
    bolt_id BIGINT COMMENT '螺栓编码',
    flm_id VARCHAR(100) COMMENT '法兰面组编码',
    node_type VARCHAR(6) COMMENT '节点类型：螺栓、法兰面',
    year_month CHAR(6) COMMENT '年月',
    pw_type VARCHAR(10) COMMENT '预警预测类型：正常、关注级预警、检查级预警、紧急级预警、故障',
    begin_time DATETIME COMMENT '预计发生起始时间',
    end_time DATETIME COMMENT '预计发生结束时间',
    confidence FLOAT COMMENT '预测置信度',
    rec_measures VARCHAR(1000) COMMENT '推荐措施',
    recent_time DATETIME COMMENT '状态时间',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    INDEX idx_node_type (node_type),
    INDEX idx_bolt_id (bolt_id),
    INDEX idx_flm_id (flm_id),
    INDEX idx_year_month (year_month)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='异常预测结果表';

-- ============================================================
-- 月度预测结果表
-- ============================================================
CREATE TABLE IF NOT EXISTS ci_month_prediction_details (
    id BIGINT PRIMARY KEY AUTO_INCREMENT COMMENT '序号主键',
    bolt_id BIGINT COMMENT '螺栓编码',
    flm_id VARCHAR(100) COMMENT '法兰面组编码',
    node_type VARCHAR(6) COMMENT '节点类型：螺栓、法兰面',
    year_month CHAR(6) COMMENT '年月',
    pw_type VARCHAR(10) COMMENT '预警预测类型：正常、关注级预警、检查级预警、紧急级预警、故障',
    begin_time DATETIME COMMENT '预计发生起始时间',
    end_time DATETIME COMMENT '预计发生结束时间',
    confidence FLOAT COMMENT '预测置信度',
    rec_measures VARCHAR(1000) COMMENT '推荐措施',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    INDEX idx_node_type (node_type),
    INDEX idx_bolt_id (bolt_id),
    INDEX idx_flm_id (flm_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='月度预测结果表';

-- ============================================================
-- 异常数据表
-- ============================================================
CREATE TABLE IF NOT EXISTS sc_anomaly_data (
    id BIGINT PRIMARY KEY AUTO_INCREMENT COMMENT '主键',
    sensor_id VARCHAR(50) COMMENT '传感器/螺栓ID',
    anomaly_value DOUBLE COMMENT '异常值',
    anomaly_type VARCHAR(50) COMMENT '异常类型：isolation_forest, zscore, iqr, sudden_change, out_of_range',
    anomaly_score DOUBLE COMMENT '异常评分',
    original_time DATETIME COMMENT '原始数据时间',
    details TEXT COMMENT '详细信息JSON',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    INDEX idx_sensor (sensor_id),
    INDEX idx_type (anomaly_type),
    INDEX idx_time (create_time)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='异常数据表';

-- ============================================================
-- 模型版本表
-- ============================================================
CREATE TABLE IF NOT EXISTS sc_model_versions (
    id BIGINT PRIMARY KEY AUTO_INCREMENT COMMENT '主键',
    model_id VARCHAR(100) COMMENT '模型标识',
    model_type VARCHAR(20) COMMENT '模型类型：bolt, flange',
    version VARCHAR(20) COMMENT '版本号',
    file_path VARCHAR(500) COMMENT '模型文件路径',
    file_hash VARCHAR(64) COMMENT '文件哈希',
    metrics TEXT COMMENT '训练指标JSON',
    config TEXT COMMENT '训练配置JSON',
    is_active TINYINT DEFAULT 0 COMMENT '是否为活动版本',
    description VARCHAR(500) COMMENT '版本描述',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    INDEX idx_model (model_id),
    INDEX idx_active (is_active)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='模型版本表';

-- ============================================================
-- 训练日志表
-- ============================================================
CREATE TABLE IF NOT EXISTS sc_training_logs (
    id BIGINT PRIMARY KEY AUTO_INCREMENT COMMENT '主键',
    session_id VARCHAR(100) COMMENT '会话ID',
    model_id VARCHAR(100) COMMENT '模型标识',
    model_type VARCHAR(20) COMMENT '模型类型',
    status VARCHAR(20) COMMENT '状态：pending, running, completed, failed',
    start_time DATETIME COMMENT '开始时间',
    end_time DATETIME COMMENT '结束时间',
    total_epochs INT COMMENT '总epoch数',
    best_val_acc FLOAT COMMENT '最佳验证准确率',
    best_val_loss FLOAT COMMENT '最佳验证损失',
    config TEXT COMMENT '训练配置JSON',
    error_message TEXT COMMENT '错误信息',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    INDEX idx_session (session_id),
    INDEX idx_model (model_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='训练日志表';

-- ============================================================
-- 模型注册中心表（智能运维增强版）
-- ============================================================
CREATE TABLE IF NOT EXISTS sc_model_registry (
    id BIGINT PRIMARY KEY AUTO_INCREMENT COMMENT '主键',
    model_type VARCHAR(20) NOT NULL COMMENT '模型类型: bolt/flange',
    node_type VARCHAR(20) NOT NULL COMMENT '节点类型',
    node_id VARCHAR(100) NOT NULL COMMENT '节点ID',
    version VARCHAR(50) NOT NULL COMMENT '版本号',
    status VARCHAR(20) NOT NULL DEFAULT 'experiment' COMMENT '状态: experiment/candidate/active/rolled_back',
    trained_at DATETIME COMMENT '训练完成时间',
    train_start_time DATETIME COMMENT '训练数据开始时间',
    train_end_time DATETIME COMMENT '训练数据结束时间',
    sample_count INT COMMENT '样本量',
    training_params TEXT COMMENT '训练参数JSON',
    metrics TEXT COMMENT '评估指标JSON',
    baseline_stats TEXT COMMENT '训练数据基线统计JSON',
    file_path VARCHAR(500) COMMENT '模型文件路径',
    file_hash VARCHAR(64) COMMENT '文件哈希',
    trained_by VARCHAR(50) DEFAULT 'manual' COMMENT '训练触发方: manual/scheduled/retrain',
    description VARCHAR(500) COMMENT '版本描述',
    is_current TINYINT(1) DEFAULT 0 COMMENT '是否为当前生效版本',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    INDEX idx_model_node (model_type, node_id),
    INDEX idx_status (status),
    INDEX idx_current (is_current),
    INDEX idx_trained_at (trained_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='模型注册中心表';

-- ============================================================
-- 数据漂移监控表
-- ============================================================
CREATE TABLE IF NOT EXISTS sc_drift_monitor (
    id BIGINT PRIMARY KEY AUTO_INCREMENT COMMENT '主键',
    node_type VARCHAR(20) NOT NULL COMMENT '节点类型',
    node_id VARCHAR(100) NOT NULL COMMENT '节点ID',
    window_days INT NOT NULL COMMENT '统计窗口天数',
    stats_time DATETIME NOT NULL COMMENT '统计时间',
    feature_stats TEXT COMMENT '输入特征统计JSON',
    prediction_stats TEXT COMMENT '预测输出统计JSON',
    drift_score DOUBLE COMMENT '漂移分数 0-1',
    drift_level VARCHAR(20) COMMENT '漂移等级: none/mild/moderate/severe',
    drift_details TEXT COMMENT '漂移详情JSON',
    baseline_version VARCHAR(50) COMMENT '对比的基线模型版本',
    triggered_retrain TINYINT(1) DEFAULT 0 COMMENT '是否触发重训',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    INDEX idx_drift_node (node_type, node_id),
    INDEX idx_drift_level (drift_level),
    INDEX idx_stats_time (stats_time)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='数据漂移监控表';

-- ============================================================
-- 告警复核任务表
-- ============================================================
CREATE TABLE IF NOT EXISTS sc_review_tasks (
    id BIGINT PRIMARY KEY AUTO_INCREMENT COMMENT '主键',
    task_no VARCHAR(50) UNIQUE NOT NULL COMMENT '任务编号',
    node_type VARCHAR(20) NOT NULL COMMENT '节点类型',
    node_id VARCHAR(100) NOT NULL COMMENT '节点ID',
    prediction_id BIGINT COMMENT '关联预测记录ID',
    prediction_time DATETIME COMMENT '预测时间',
    predicted_status VARCHAR(20) COMMENT '预测状态',
    predicted_status_code INT COMMENT '预测状态码',
    confidence DOUBLE COMMENT '置信度',
    risk_score DOUBLE COMMENT '风险分数',
    diagnosis_summary TEXT COMMENT '诊断摘要',
    suggested_action VARCHAR(500) COMMENT '建议动作',
    model_version VARCHAR(50) COMMENT '使用的模型版本',
    status VARCHAR(30) NOT NULL DEFAULT 'pending' COMMENT '处理状态',
    assignee VARCHAR(50) COMMENT '复核人',
    accepted_at DATETIME COMMENT '受理时间',
    reviewed_at DATETIME COMMENT '复核时间',
    review_conclusion VARCHAR(30) COMMENT '复核结论',
    on_site_note TEXT COMMENT '现场备注',
    maintenance_completed TINYINT(1) DEFAULT 0 COMMENT '是否完成维修',
    completed_at DATETIME COMMENT '完成时间',
    data_label VARCHAR(50) COMMENT '数据标签用于回流',
    feedback_text TEXT COMMENT '反馈文本',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    INDEX idx_review_node (node_type, node_id),
    INDEX idx_review_status (status),
    INDEX idx_review_conclusion (review_conclusion),
    INDEX idx_prediction_time (prediction_time)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='告警复核任务表';

-- ============================================================
-- 预测调用记录表
-- ============================================================
CREATE TABLE IF NOT EXISTS sc_prediction_records (
    id BIGINT PRIMARY KEY AUTO_INCREMENT COMMENT '主键',
    node_type VARCHAR(20) NOT NULL COMMENT '节点类型',
    node_id VARCHAR(100) NOT NULL COMMENT '节点ID',
    prediction_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '预测时间',
    model_version_id BIGINT COMMENT '使用的模型版本ID',
    model_version VARCHAR(50) COMMENT '模型版本号',
    status_code INT COMMENT '预测状态码',
    status VARCHAR(20) COMMENT '预测状态',
    confidence DOUBLE COMMENT '置信度',
    risk_score DOUBLE COMMENT '风险分数',
    input_data_hash VARCHAR(64) COMMENT '输入数据哈希',
    input_data_summary TEXT COMMENT '输入数据摘要JSON',
    prediction_detail TEXT COMMENT '预测详情JSON',
    review_task_id BIGINT COMMENT '关联复核任务ID',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    INDEX idx_record_node (node_type, node_id),
    INDEX idx_record_time (prediction_time),
    INDEX idx_model_version (model_version)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='预测调用记录表';

-- ============================================================
-- 重训任务表
-- ============================================================
CREATE TABLE IF NOT EXISTS sc_retraining_tasks (
    id BIGINT PRIMARY KEY AUTO_INCREMENT COMMENT '主键',
    task_no VARCHAR(50) UNIQUE NOT NULL COMMENT '任务编号',
    model_type VARCHAR(20) NOT NULL COMMENT '模型类型',
    node_id VARCHAR(100) NOT NULL COMMENT '节点ID',
    trigger_reason VARCHAR(30) COMMENT '触发原因: drift/manual/scheduled',
    drift_report_id BIGINT COMMENT '关联漂移报告ID',
    status VARCHAR(20) NOT NULL DEFAULT 'pending' COMMENT '状态',
    priority VARCHAR(10) DEFAULT 'medium' COMMENT '优先级: high/medium/low',
    assigned_to VARCHAR(50) COMMENT '指派给',
    new_model_version VARCHAR(50) COMMENT '新模型版本号',
    result_metrics TEXT COMMENT '重训结果指标JSON',
    error_message TEXT COMMENT '错误信息',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    started_at DATETIME COMMENT '开始时间',
    completed_at DATETIME COMMENT '完成时间',
    INDEX idx_retrain_status (status),
    INDEX idx_retrain_node (model_type, node_id),
    INDEX idx_created (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='重训任务表';

-- ============================================================
-- 诊断报告表
-- ============================================================
CREATE TABLE IF NOT EXISTS sc_diagnostic_reports (
    id BIGINT PRIMARY KEY AUTO_INCREMENT COMMENT '主键',
    node_type VARCHAR(20) NOT NULL COMMENT '节点类型',
    node_id VARCHAR(100) NOT NULL COMMENT '节点ID',
    prediction_id BIGINT COMMENT '关联预测记录ID',
    report_type VARCHAR(20) NOT NULL COMMENT '报告类型: bolt/flange',
    structured_result TEXT COMMENT '结构化诊断结果JSON',
    text_summary TEXT COMMENT '文本摘要',
    evidence_points TEXT COMMENT '关键证据点JSON',
    generated_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '生成时间',
    model_version VARCHAR(50) COMMENT '使用的模型版本',
    INDEX idx_report_node (node_type, node_id),
    INDEX idx_generated (generated_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='诊断报告表';

-- ============================================================
-- 插入示例数据
-- ============================================================

-- 插入示例螺栓数据
INSERT INTO sc_bolt_data (sensor_id, collector_id, splitter_num, position, ptf, create_time) VALUES
(1001, 123, 456, 'A面', 605.23, '2025-04-23 19:00:02'),
(1001, 123, 456, 'A面', 608.88, '2025-04-23 19:01:03'),
(1001, 123, 456, 'A面', 612.53, '2025-04-23 19:02:04'),
(1001, 123, 456, 'A面', 609.73, '2025-04-23 19:03:06'),
(1002, 123, 456, 'A面', 598.37, '2025-04-23 19:00:01'),
(1002, 123, 456, 'A面', 596.35, '2025-04-23 19:01:01'),
(1002, 123, 456, 'A面', 601.97, '2025-04-23 19:02:01'),
(1003, 123, 456, 'B面', 682.23, '2025-04-23 19:00:02'),
(1003, 123, 456, 'B面', 687.88, '2025-04-23 19:01:03'),
(1003, 123, 456, 'B面', 688.53, '2025-04-23 19:02:04'),
(1004, 123, 456, 'B面', 456.37, '2025-04-28 07:00:01'),
(1004, 123, 456, 'B面', 526.35, '2025-04-28 07:01:01'),
(1004, 123, 456, 'B面', 458.97, '2025-04-28 07:02:01');

-- 生成更多测试数据（100条）
DELIMITER //
CREATE PROCEDURE IF NOT EXISTS generate_test_data()
BEGIN
    DECLARE i INT DEFAULT 0;
    DECLARE base_time DATETIME DEFAULT '2025-04-01 00:00:00';

    WHILE i < 100 DO
        INSERT INTO sc_bolt_data (sensor_id, collector_id, splitter_num, position, ptf, create_time)
        VALUES (
            1001,
            123,
            456,
            'A面',
            600 + (RAND() * 40 - 20),
            DATE_ADD(base_time, INTERVAL i MINUTE)
        );
        SET i = i + 1;
    END WHILE;
END //
DELIMITER ;

CALL generate_test_data();
DROP PROCEDURE IF EXISTS generate_test_data;

-- 显示创建的表
SHOW TABLES;
