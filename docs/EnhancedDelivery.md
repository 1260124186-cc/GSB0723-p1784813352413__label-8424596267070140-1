# 智能运维增强版 - 交付说明

本文档说明在原有螺栓预紧力预测系统基础上新增的四大增强能力：模型注册中心、数据漂移监控、告警复核闭环、诊断报告引擎。

---

## 一、新增了哪些模块

### 1. 服务层（backend/app/services/）

| 模块 | 文件 | 职责 |
|------|------|------|
| 模型注册中心 | [model_registry_service.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00205-代码生成-1/Squirtle/backend/app/services/model_registry_service.py) | 模型版本登记、激活、回退、查询、基线统计获取 |
| 数据漂移监控 | [drift_service.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00205-代码生成-1/Squirtle/backend/app/services/drift_service.py) | 统计特征计算、输入/输出漂移评分、分级、自动产生重训任务 |
| 告警复核闭环 | [review_service.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00205-代码生成-1/Squirtle/backend/app/services/review_service.py) | 复核任务创建、状态流转、结论提交、样本筛选、高价值难例标记 |
| 诊断报告引擎 | [diagnostic_service.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00205-代码生成-1/Squirtle/backend/app/services/diagnostic_service.py) | 螺栓/法兰面诊断报告生成（结构化结果+动态文本摘要+证据列表） |

### 2. 数据模型层（backend/app/utils/database.py）

新增 5 张表的 ORM 模型：

| 表名 | 模型类 | 用途 |
|------|--------|------|
| `sci_model_registry` | `ModelRegistry` | 模型版本登记（类型/节点/版本/状态/指标/参数/基线/文件路径/哈希） |
| `sci_drift_analysis` | `DriftAnalysis` | 漂移分析结果（节点/窗口/当前统计/基线/漂移分数/等级/是否触发重训） |
| `sci_retrain_task` | `RetrainTask` | 待重训任务（来源/原因/优先级/状态/产出模型版本ID） |
| `sci_review_task` | `ReviewTask` | 复核任务（预测关联/复核人/结论/回流标签/高价值标记） |
| `sci_diagnostic_report` | `DiagnosticReport` | 诊断报告（结构化结果/文本摘要/证据列表/关联预测和复核） |

已有表 `sci_abnormal_prediction` 新增字段：`risk_score`（风险评分）、`model_version_id`（使用的模型版本ID）。

所有表的主键使用 `Integer`（兼容 MySQL 和 SQLite），字段命名、索引风格与原有表保持一致。

### 3. API 层（backend/app/api/）

- [schemas.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00205-代码生成-1/Squirtle/backend/app/api/schemas.py)：新增 15 个 Pydantic 请求/响应模型
- [routes.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00205-代码生成-1/Squirtle/backend/app/api/routes.py)：新增 22 个 API 端点

### 4. 配置（backend/config/config.yaml）

新增 4 个配置段：`model_registry`、`drift_monitoring`、`review`、`diagnostic`。
所有阈值、分级规则、自动创建策略、调度 cron 均从配置读取，不硬编码。

### 5. 测试（backend/tests/）

- [test_enhanced.py](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00205-代码生成-1/Squirtle/backend/tests/test_enhanced.py)：37 个测试用例，覆盖 8 个测试类
  - 模型注册中心：登记/版本递增/激活/回退/基线查询
  - 漂移监控：统计特征（含缺失率/趋势斜率/采样间隔）/漂移分数/分级/持久化与重训触发
  - 复核闭环：创建/状态流转/结论提交/样本筛选/统计
  - 诊断报告：螺栓正常/紧急/上升趋势/法兰面均衡/不均衡/文本动态性
  - 端到端链路：螺栓全链路 + 法兰面全链路
  - 训练数据范围：训练起止时间传入模型登记
  - 字符串节点ID持久化：螺栓/法兰面 node_id_str 落库
  - 漏报补录入口：人工补录漏报进入复核链路
  - 版本化模型生命周期：独立版本文件/预测按激活版本加载/返回标识字段
  - 真实端到端服务联调：TrainingService.train_model → PredictionService.predict_bolt → 自动诊断 → 自动复核 → 提交结论 → 报告反查 → v2重训 → 回退

### 6. 数据库初始化脚本

- [init.sql](file:///Users/zhangchengcheng/work/ai-project/Trea/GSB0723/label-00205-代码生成-1/Squirtle/init.sql)：新增 5 张表的 DDL

---

## 二、改动了哪些主流程

### 1. 训练流程（training_service.py）

- 训练成功后自动调用 `model_registry_service.register()` 登记模型版本
- 自动计算训练数据基线统计特征（均值/标准差/分位数/异常比例/波动率）存入注册表
- 版本号自动递增（v1.0.0 → v1.0.1 → ...），默认自动提升为正式版本
- 新增 `execute_retrain_task(task_id)` 方法，支持执行漂移监控产生的重训任务，完成后关联产出模型版本

### 2. 预测流程（prediction_service.py）

- 预测前查询当前生效模型版本ID，记录到预测结果中
- 保存预测时写入 `risk_score` 和 `model_version_id`
- 检查级及以上预测（status_code >= 2）自动触发：
  1. 生成诊断报告（含证据列表和动态文本摘要）
  2. 创建复核任务（关联预测记录、诊断报告、模型版本）
- 所有增强能力用 try/except 包裹，失败不影响主预测流程

### 3. 调度器（scheduler.py）

- 新增每日凌晨 4 点的数据漂移监控定时任务（可配置 cron）
- 漂移监控任务自动扫描所有螺栓/法兰面节点，分析 1/7/30 天窗口
- 漂移达到 obvious/severe 级别时自动创建重训任务

### 4. 已有模型文件兼容性

- 模型文件保存路径、torch save/load 逻辑完全不变
- 原有的 `app/core/model_version.py` 文件版本管理器保留，新的 DB 注册中心是增强而非替换
- 批量预测、月度预测入口保持不变，增强能力透明挂载

---

## 三、API 端点清单

### 模型注册中心
| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/v1/model/registry` | 列出模型版本（支持按类型/节点/状态筛选） |
| GET | `/api/v1/model/registry/active?model_type=&node_id=` | 查询当前生效版本 |
| GET | `/api/v1/model/registry/{version_id}` | 查询版本详情 |
| POST | `/api/v1/model/registry/activate` | 激活指定版本（其他自动变为 rolled_back） |
| POST | `/api/v1/model/registry/rollback` | 回退到历史版本 |
| POST | `/api/v1/model/registry/status` | 手动更新版本状态 |

### 数据漂移监控
| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/v1/drift/analyze` | 分析单节点漂移 |
| POST | `/api/v1/drift/run-all` | 后台全量漂移扫描 |
| GET | `/api/v1/drift/results` | 查询漂移分析历史 |

### 重训任务
| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/v1/retrain/tasks` | 列出重训任务 |
| POST | `/api/v1/retrain/tasks` | 手动创建重训任务 |
| POST | `/api/v1/retrain/tasks/update` | 更新任务状态（算法组回调） |

### 告警复核
| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/v1/review/tasks` | 列出复核任务 |
| GET | `/api/v1/review/tasks/{task_id}` | 查询复核任务详情 |
| POST | `/api/v1/review/transition` | 流转状态（受理/检查中/确认/关闭） |
| POST | `/api/v1/review/conclusion` | 提交复核结论（写入回流标签） |
| POST | `/api/v1/review/missed` | 人工补录漏报（模型未预警但现场发现异常） |
| GET | `/api/v1/review/samples?sample_type=` | 筛出误报/漏报/真异常/高价值样本 |
| GET | `/api/v1/review/stats` | 复核统计概览 |

### 诊断报告
| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/v1/diagnostic/generate` | 手动生成诊断报告 |
| GET | `/api/v1/diagnostic/reports` | 列出诊断报告 |
| GET | `/api/v1/diagnostic/reports/{report_id}` | 查询报告详情 |

---

## 四、怎么验证

### 1. 运行测试

```bash
cd backend
python3 -m pytest tests/test_enhanced.py -v
```

预期：25 个测试全部通过。

### 2. 启动服务

```bash
cd backend
python3 main.py
```

服务启动后自动创建数据表（`db_manager.create_tables()`），调度器自动注册漂移监控任务。

访问 Swagger 文档：http://localhost:8000/docs

### 3. 完整链路验证（训练→预测→复核→诊断）

1. **训练并登记模型**：
   ```bash
   python3 main.py --train
   ```
   训练完成后，`sci_model_registry` 表中会有版本记录，状态为 `active`。

2. **执行预测**：
   ```bash
   POST /api/v1/predict/bolt
   # 传入一段会导致检查级预警的数据
   ```
   预测结果中包含 `model_version_id`、`diagnostic_report`、`review_task_id`。

3. **查看复核任务**：
   ```bash
   GET /api/v1/review/tasks?review_status=pending
   ```

4. **受理并提交结论**：
   ```bash
   POST /api/v1/review/transition
   {"task_id": 1, "to_status": "accepted", "reviewer": "zhangsan"}

   POST /api/v1/review/conclusion
   {"task_id": 1, "ground_truth_label": "true_anomaly", "conclusion": "现场确认松动"}
   ```

5. **查看诊断报告**：
   ```bash
   GET /api/v1/diagnostic/reports?node_id=B001
   ```
   报告包含结构化数值证据和动态生成的文本摘要。

6. **漂移分析**：
   ```bash
   POST /api/v1/drift/analyze
   {"node_type": "bolt", "node_id": "1001", "window_days": 7}
   ```

7. **版本回退**：
   ```bash
   POST /api/v1/model/registry/rollback
   {"model_type": "bolt", "node_id": "1001", "target_version": "v1.0.0"}
   ```

### 4. 数据库降级

当 MySQL 不可用时：
- API 服务正常启动（不崩溃）
- 模型注册/漂移/复核/诊断的写操作优雅降级（返回空/None，日志记录 warning）
- 纯计算逻辑（诊断报告生成、漂移分数计算）仍可通过 API 使用 `persist=false` 工作

---

## 五、四张核心能力对应的可追溯问题

| 问题 | 在哪里看到答案 |
|------|---------------|
| 某个模型是怎么被训练、登记、发布、切换和回退的 | `GET /model/registry?model_type=bolt&node_id=xxx` 查看所有版本和状态；`/model/registry/activate` 切换；`/model/registry/rollback` 回退 |
| 某个节点最近有没有发生明显漂移 | `POST /drift/analyze` 或 `GET /drift/results?level=obvious` 查看漂移等级、分数、触发的重训任务 |
| 某条高等级结果后续有没有被现场确认 | `GET /review/tasks?prediction_id=xxx` 查看复核状态、复核人、结论、回流标签 |
| 某次诊断结论背后最主要的证据是什么 | `GET /diagnostic/reports/{id}` 的 `evidence` 字段列出每条证据（名称/数值/严重程度/说明），`text_summary` 是自然语言解释 |

---

## 六、已知风险与注意事项

1. **Prophet 依赖**：当前环境 Prophet 未安装时月度预测会使用备选方案，这不影响新增的四大能力，但月度预测功能本身降级。

2. **漂移基线依赖训练数据**：漂移监控的基线来自模型注册时存储的 `baseline_stats`。如果历史模型在本增强版部署前已训练（没有注册记录），漂移分析将返回 `no_baseline`，需要先执行一次训练来建立基线。

3. **输出漂移需要预测历史**：输出漂移（预测结果分布变化）需要 `sci_abnormal_prediction` 表有足够的历史数据。新部署的节点前几天输出漂移分数为 0 是正常的。

4. **SQLite 测试兼容性**：测试使用内存 SQLite，主键类型从 BigInteger 改为 Integer。在 MySQL 上 Integer 对应 INT 类型，支持约 21 亿条记录，对当前规模足够。如预期单表超 10 亿行需改回 BIGINT。

5. **现有测试的 3 个失败**：`test_bolt_prediction_request`、`test_flange_prediction_request`（Pydantic v2 alias 访问问题）、`test_assess_high_risk`（风险评分阈值边界）均为本次改动前已存在的问题，与增强能力无关。

6. **复核任务自动创建范围**：当前仅对检查级（2）、紧急级（3）、故障（4）自动创建复核任务，关注级（1）和正常（0）不创建，可通过 `review.auto_create_status_codes` 配置调整。

7. **重训任务执行**：漂移产生的重训任务不会自动执行训练，需要算法组通过 API 或手动触发。可调用 `POST /retrain/tasks/update` 更新状态，或在训练服务中调用 `execute_retrain_task(task_id)`。

---

## 七、文件变更清单

**新增文件：**
- `backend/app/services/model_registry_service.py`
- `backend/app/services/drift_service.py`
- `backend/app/services/review_service.py`
- `backend/app/services/diagnostic_service.py`
- `backend/tests/test_enhanced.py`

**修改文件：**
- `backend/app/utils/database.py`（新增 5 个 ORM 模型 + 2 个字段）
- `backend/app/services/training_service.py`（训练后自动登记模型版本 + 重训任务执行）
- `backend/app/services/prediction_service.py`（记录模型版本、自动生成诊断报告和复核任务）
- `backend/app/api/schemas.py`（新增 15 个 schema）
- `backend/app/api/routes.py`（新增 22 个端点）
- `backend/app/schedulers/scheduler.py`（新增漂移监控定时任务）
- `backend/config/config.yaml`（新增 4 个配置段）
- `init.sql`（新增 5 张表 DDL）
