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
    bolt_id BIGINT COMMENT '螺栓编码（数字型）',
    flm_id VARCHAR(100) COMMENT '法兰面组编码',
    node_id_str VARCHAR(100) COMMENT '节点ID字符串（兼容非数字螺栓ID）',
    node_type VARCHAR(6) COMMENT '节点类型：螺栓、法兰面',
    year_month CHAR(6) COMMENT '年月',
    pw_type VARCHAR(10) COMMENT '预警预测类型：正常、关注级预警、检查级预警、紧急级预警、故障',
    begin_time DATETIME COMMENT '预计发生起始时间',
    end_time DATETIME COMMENT '预计发生结束时间',
    confidence FLOAT COMMENT '预测置信度',
    rec_measures VARCHAR(1000) COMMENT '推荐措施',
    recent_time DATETIME COMMENT '状态时间',
    risk_score FLOAT COMMENT '风险评分',
    model_version_id BIGINT COMMENT '使用的模型版本ID',
    create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    INDEX idx_node_type (node_type),
    INDEX idx_bolt_id (bolt_id),
    INDEX idx_flm_id (flm_id),
    INDEX idx_node_id_str (node_id_str),
    INDEX idx_year_month (year_month),
    INDEX idx_ap_create_time (create_time)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='异常预测结果表';

-- 已有表升级语句（首次部署可忽略）
-- ALTER TABLE sci_abnormal_prediction ADD COLUMN node_id_str VARCHAR(100) COMMENT '节点ID字符串';
-- ALTER TABLE sci_abnormal_prediction ADD COLUMN risk_score FLOAT COMMENT '风险评分';
-- ALTER TABLE sci_abnormal_prediction ADD COLUMN model_version_id BIGINT COMMENT '使用的模型版本ID';
-- ALTER TABLE sci_abnormal_prediction ADD INDEX idx_node_id_str (node_id_str);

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
-- 智能运维增强版: 模型注册中心
-- ============================================================
CREATE TABLE IF NOT EXISTS sci_model_registry (
    id INT PRIMARY KEY AUTO_INCREMENT COMMENT '主键',
    model_type VARCHAR(20) NOT NULL COMMENT '模型类型: bolt/flange',
    node_type VARCHAR(20) NOT NULL COMMENT '节点类型: bolt/flange',
    node_id VARCHAR(100) NOT NULL COMMENT '节点ID',
    version VARCHAR(20) NOT NULL COMMENT '版本号 e.g. v1.0.3',
    status VARCHAR(20) NOT NULL DEFAULT 'candidate' COMMENT 'experiment/candidate/active/rolled_back/archived',
    trained_at DATETIME COMMENT '训练时间',
    trained_by VARCHAR(100) COMMENT '训练触发人/任务ID',
    data_start DATETIME COMMENT '训练数据起始时间',
    data_end DATETIME COMMENT '训练数据截止时间',
    sample_count INT COMMENT '样本量',
    training_params JSON COMMENT '关键训练参数',
    metrics JSON COMMENT '主要评估指标',
    file_path VARCHAR(500) COMMENT '模型文件路径',
    file_hash VARCHAR(64) COMMENT '模型文件MD5',
    baseline_stats JSON COMMENT '训练数据基线统计特征',
    notes VARCHAR(500) COMMENT '备注',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '登记时间',
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    INDEX idx_mr_node (model_type, node_id),
    INDEX idx_mr_status (status),
    INDEX idx_mr_active (model_type, node_id, status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='模型注册中心';

-- ============================================================
-- 智能运维增强版: 数据漂移分析结果
-- ============================================================
CREATE TABLE IF NOT EXISTS sci_drift_analysis (
    id INT PRIMARY KEY AUTO_INCREMENT COMMENT '主键',
    node_type VARCHAR(20) NOT NULL COMMENT '节点类型: bolt/flange',
    node_id VARCHAR(100) NOT NULL COMMENT '节点ID',
    window VARCHAR(10) NOT NULL COMMENT '窗口: 1d/7d/30d',
    analyzed_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '分析时间',
    model_version_id BIGINT COMMENT '对比的模型版本ID',
    current_stats JSON COMMENT '当前数据统计特征',
    baseline_stats JSON COMMENT '基线统计特征',
    input_drift_score FLOAT COMMENT '输入漂移分数 0-1',
    output_drift_score FLOAT COMMENT '输出漂移分数 0-1',
    drift_level VARCHAR(20) NOT NULL COMMENT 'none/slight/obvious/severe',
    input_detail JSON COMMENT '输入漂移详情',
    output_detail JSON COMMENT '输出漂移详情',
    triggered_retrain TINYINT DEFAULT 0 COMMENT '是否触发了重训任务',
    retrain_task_id BIGINT COMMENT '关联的重训任务ID',
    summary VARCHAR(1000) COMMENT '分析摘要',
    INDEX idx_da_node_window (node_type, node_id, `window`),
    INDEX idx_da_level (drift_level),
    INDEX idx_da_time (analyzed_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='数据漂移分析结果';

-- ============================================================
-- 智能运维增强版: 待重训任务
-- ============================================================
CREATE TABLE IF NOT EXISTS sci_retrain_task (
    id INT PRIMARY KEY AUTO_INCREMENT COMMENT '主键',
    model_type VARCHAR(20) NOT NULL COMMENT '模型类型: bolt/flange',
    node_type VARCHAR(20) NOT NULL COMMENT '节点类型',
    node_id VARCHAR(100) NOT NULL COMMENT '节点ID',
    trigger_source VARCHAR(20) NOT NULL COMMENT 'drift/manual/schedule',
    reason VARCHAR(1000) COMMENT '触发原因',
    drift_analysis_id BIGINT COMMENT '关联漂移分析ID',
    status VARCHAR(20) NOT NULL DEFAULT 'pending' COMMENT 'pending/processing/done/failed/cancelled',
    priority INT DEFAULT 5 COMMENT '优先级 1-10',
    params JSON COMMENT '训练参数覆盖',
    result_model_version_id BIGINT COMMENT '完成后产出的模型版本ID',
    created_by VARCHAR(100) COMMENT '创建人',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    completed_at DATETIME COMMENT '完成时间',
    result_message VARCHAR(1000) COMMENT '结果说明',
    INDEX idx_rtask_status (status),
    INDEX idx_rtask_node (model_type, node_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='待重训任务';

-- ============================================================
-- 智能运维增强版: 告警复核任务
-- ============================================================
CREATE TABLE IF NOT EXISTS sci_review_task (
    id INT PRIMARY KEY AUTO_INCREMENT COMMENT '主键',
    prediction_id BIGINT COMMENT '关联预测记录ID',
    node_type VARCHAR(20) NOT NULL COMMENT '节点类型: bolt/flange',
    node_id VARCHAR(100) NOT NULL COMMENT '节点ID',
    predict_time DATETIME COMMENT '预测时间',
    predict_status VARCHAR(20) COMMENT '预测状态',
    status_code INT COMMENT '状态码 0-4',
    confidence FLOAT COMMENT '置信度',
    risk_score FLOAT COMMENT '风险评分',
    diagnosis VARCHAR(1000) COMMENT '诊断摘要',
    recommendation VARCHAR(1000) COMMENT '建议动作',
    model_version_id BIGINT COMMENT '使用的模型版本ID',
    review_status VARCHAR(30) NOT NULL DEFAULT 'pending' COMMENT 'pending/accepted/checking/confirmed_anomaly/confirmed_false/repair_done/closed',
    reviewer VARCHAR(100) COMMENT '复核人',
    review_time DATETIME COMMENT '受理/复核时间',
    conclusion VARCHAR(1000) COMMENT '复核结论',
    site_note VARCHAR(2000) COMMENT '现场备注',
    ground_truth_label VARCHAR(30) COMMENT 'true_anomaly/false_alarm/missed/severe/normal',
    is_high_value TINYINT DEFAULT 0 COMMENT '是否高价值难例',
    diagnostic_report_id BIGINT COMMENT '关联诊断报告ID',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    closed_at DATETIME COMMENT '关闭时间',
    INDEX idx_rv_status (review_status),
    INDEX idx_rv_node (node_type, node_id),
    INDEX idx_rv_prediction (prediction_id),
    INDEX idx_rv_label (ground_truth_label),
    INDEX idx_rv_create (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='告警复核任务';

-- ============================================================
-- 智能运维增强版: 诊断报告
-- ============================================================
CREATE TABLE IF NOT EXISTS sci_diagnostic_report (
    id INT PRIMARY KEY AUTO_INCREMENT COMMENT '主键',
    node_type VARCHAR(20) NOT NULL COMMENT '节点类型: bolt/flange',
    node_id VARCHAR(100) NOT NULL COMMENT '节点ID',
    prediction_id BIGINT COMMENT '关联预测记录ID',
    review_task_id BIGINT COMMENT '关联复核任务ID',
    status_code INT COMMENT '状态码',
    structured_result JSON COMMENT '结构化诊断结果',
    text_summary TEXT COMMENT '面向人的文本摘要',
    evidence JSON COMMENT '主要证据列表',
    generated_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '生成时间',
    model_version_id BIGINT COMMENT '使用的模型版本ID',
    INDEX idx_dr_node (node_type, node_id),
    INDEX idx_dr_pred (prediction_id),
    INDEX idx_dr_time (generated_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='诊断报告';

-- 为已有异常预测表补充字段（如果不存在）
-- ALTER TABLE sci_abnormal_prediction ADD COLUMN risk_score FLOAT COMMENT '风险评分';
-- ALTER TABLE sci_abnormal_prediction ADD COLUMN model_version_id BIGINT COMMENT '使用的模型版本ID';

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
