# 螺栓预紧力预测系统 · 智能运维增强版 交付说明

本次在原有「能跑通的算法服务」基础上，增补了四块长期运行 + 持续改进能力：
**模型注册中心、数据漂移监控、告警复核闭环、诊断报告引擎**。所有增强能力
均复用现有训练服务、预测服务、调度器、数据库层与 API 结构，未拆分独立服务，
也未引入重型 MLOps 平台。

---

## 一、新增了哪些模块

### 1. 新增服务（`backend/app/services/`）

| 文件 | 作用 | 关键点 |
|------|------|--------|
| `model_registry_service.py` | 模型注册中心 | 训练后登记版本；多版本共存 + 阶段区分（实验/候选/正式/归档/已回退）；查询生效版本；历史版本回退。复用 `app/core/model_version.py` 做文件快照与版本号生成 |
| `drift_service.py` | 数据漂移监控 | 按螺栓/法兰面统计 1/7/30 天特征并与训练基线比较，分级（none/slight/moderate/severe）；输出漂移检测；达阈值自动建重训任务。`compute_feature_stats` / `classify_drift` 为纯函数 |
| `review_service.py` | 告警复核闭环 | 高等级结果建复核任务；7 态状态机；结论沉淀可回流样本；筛选误报/漏报/高价值难例；统一重训任务入口 |
| `diagnosis_service.py` | 诊断报告引擎 | 螺栓/法兰面结构化证据 + 动态文本摘要；`build_bolt_evidence`/`build_flange_evidence` 为纯 numpy，不依赖 torch/DB |

设计上，四个服务的**计算核心都是纯函数 / 纯 numpy**，持久化与数据读取单独封装，
数据库不可用时全部降级（内存或空结果），不影响主链路与 API 启动。

### 2. 新增数据表（`backend/app/utils/database.py` + `init.sql`）

| 表名 | 用途 |
|------|------|
| `sci_model_registry` | 模型版本登记：类型/节点/版本/阶段/训练时间/数据范围/样本量/参数/指标/基线/文件路径/状态 |
| `sci_drift_report` | 漂移报告：窗口/分级/评分/特征统计/基线/输出漂移/是否触发重训 |
| `sci_retrain_task` | 重训任务：来源(drift/review/manual)/优先级/状态/详情 |
| `sci_review_task` | 复核任务：预测关联/状态/复核人/结论/现场备注/回流标签 |
| `sci_diagnosis_report` | 诊断报告：结构化证据 JSON + 文本摘要 |

`sci_abnormal_prediction` 增加 `model_id` / `model_version` / `risk_score` 三列，
用于追溯「某条预测用了哪个模型版本」。ORM 写法、索引风格与现有表保持一致
（`BigInteger` 主键、`Index(...)`、`create_time` 默认值、中文 comment）。

### 3. 新增配置段（`backend/config/config.yaml`）

新增 `model_registry` / `drift_monitoring` / `review` / `diagnosis` 四段，
把**阈值、分级规则、生效策略、触发复核的等级、自动重训分级、难例区间**等
全部下沉到配置，未在代码里写死。

### 4. 新增 API（`backend/app/api/routes.py` + `schemas.py`）

- 模型注册中心：`GET /registry/versions/{model_type}/{node_id}`、
  `GET /registry/active/{...}`、`POST /registry/activate`（回退/切换）、
  `POST /registry/stage`
- 漂移监控：`POST /drift/analyze`、`POST /drift/analyze-all`、
  `GET /drift/reports`、`GET /drift/retrain-tasks`
- 复核闭环：`GET /review/tasks`、`POST /review/tasks/{id}/submit`、
  `GET /review/feedback-samples`
- 诊断报告：`GET /diagnosis/reports`、`POST /diagnosis/bolt`、`POST /diagnosis/flange`

### 5. 新增测试（`backend/tests/test_enhancements.py`）

覆盖诊断引擎、漂移分级、复核状态机、模型注册、端到端链路，共 **20 个用例全部通过**。

---

## 二、改动了哪些主流程（增强自然挂入，未重写旧结构）

- **训练主链路** `training_service.py`：`_train_single_bolt` / `_train_single_flange`
  训练保存后调用 `_register_model_version(...)`，自动登记版本 + 计算训练基线。
  原有训练/CSV/批量训练入口保持不变。
- **预测主链路** `prediction_service.py`：新增 `_resolve_model_version`（记录本次预测
  所用版本，写入结果与 `sci_abnormal_prediction`）与 `_post_process_result`
  （生成诊断报告 + 高等级自动建复核任务）。`predict_bolt`/`predict_flange`/批量预测
  入口签名不变，仅返回体多了 `model_version`/`diagnosis_report`/`review_task_id`。
- **调度器** `scheduler.py`：新增 `_drift_monitoring_job` 及 `drift_monitoring_job`
  定时任务（默认每天 04:00），复用现有 APScheduler 结构。训练/预测/月度三大原有
  任务保持不变。
- **降级策略**：DB 不可用时，注册/漂移/复核走内存或空结果，预测仍正常返回；
  `get_db()` 已支持 yield None，新代码均判空处理，`main.py` 启动不受影响。

---

## 三、怎么验证

### 1. 运行增强能力测试（无需数据库、无需 torch）

```bash
cd backend
python3 -m pytest tests/test_enhancements.py -v
```

预期：`20 passed`。覆盖：
- 诊断引擎能识别持续衰减/安全区间偏差/组内不均衡/注意力影响最大螺栓，且文本随数据变化
- 漂移分级 none→severe 阈值正确
- 复核状态机拒绝非法流转、正确推断结论、筛出误报样本
- 模型注册多版本 + 回退生效版本
- 端到端：高等级预测 → 建复核任务 → 走完 7 态闭环 → 结论 `true_positive`

### 2. 校验数据表结构（用 sqlite 快速验证 ORM）

```bash
cd backend
python3 -c "from sqlalchemy import create_engine; from app.utils.database import Base; \
e=create_engine('sqlite:///:memory:'); Base.metadata.create_all(e); \
print(sorted(Base.metadata.tables))"
```

预期能看到 5 张新表 + 原有表全部建成。

### 3. 生产环境完整链路（需 MySQL + torch）

```bash
# 初始化库表（含新增表与新列）
mysql -uroot < init.sql
cd backend && pip install -r requirements.txt

# 训练 -> 自动登记版本
python3 main.py --train

# 启动服务后依次调用：
#   POST /api/v1/predict/bolt         产生预测（若高等级会自动建复核任务）
#   GET  /api/v1/registry/versions/bolt/1001   查看该螺栓模型版本
#   GET  /api/v1/review/tasks         查看复核任务
#   POST /api/v1/review/tasks/{id}/submit  提交复核结论
#   GET  /api/v1/diagnosis/reports    查看诊断报告
#   POST /api/v1/drift/analyze        触发漂移分析
python3 main.py
```

四个可追溯目标均可闭环查询：
- **模型如何被训练/登记/发布/切换/回退**：`sci_model_registry` + `/registry/*`
- **某节点最近是否明显漂移**：`/drift/analyze`、`/drift/reports`
- **某条高等级结果是否被现场确认**：`/review/tasks`、复核任务 status/conclusion
- **某次诊断结论的主要证据**：诊断报告 `evidence.reasons` + `summary_text`

---

## 四、已知风险与限制

1. **运行环境依赖**：验证环境为 Python 3.9 且未安装 `torch`/`prophet`/`pymysql`。
   因此本地跑的是增强能力的**纯计算 + 内存降级路径**；完整训练/预测/入库需在装有
   `requirements.txt` 全量依赖 + MySQL 的环境执行。增强代码本身不新增重依赖。
2. **漂移基线依赖训练登记**：漂移比较需要该节点已有登记版本的 `baseline_stats`。
   首次上线、或历史模型未经新训练服务登记时，漂移分析会返回「无基线，无法比较」，
   需先用增强后的训练链路重新训练一次以建立基线。
3. **漂移权重/阈值为经验默认值**：`drift_monitoring` 下的权重、参考变化量、分级阈值
   是初始经验值，建议算法组用真实产线/班次/季节数据回标后再调优。
4. **法兰面螺栓风险为规则近似**：诊断引擎中法兰面单螺栓风险分是「偏离中心 + 波动率」
   的规则式估计，非模型输出；若模型能给出更细的螺栓级概率，可替换 `build_flange_evidence`
   内的评分逻辑。
5. **SQLAlchemy 兼容告警**：`database.py` 里 `declarative_base()` 与
   `conn.execute("SELECT 1")` 为 2.0 前写法（属既有代码），会有 Deprecation 警告；
   本次未改动以免影响既有行为，建议后续统一迁移到 `text()`。
6. **回退与文件版本一致性**：`set_active_version(restore_file=True)` 会用文件版本管理器
   把历史 `.pt` 恢复为当前文件；若模型文件被外部手工替换过，文件哈希可能与登记记录
   不一致，建议以注册中心为准、避免手工改动 `trained_models/`。
7. **状态机为单向推进**：复核状态机不支持回退到更早状态（如从「现场检查中」退回
   「待复核」），如需撤销需新建任务；这是有意为之以保证审计链清晰。

---

## 五、第二轮补强（主链路真正闭环 + 真实集成验证）

针对「主预测入口只返回旧版状态、历史预测用的哪个版本查不到、端到端没真正走主链路」
的反馈，本轮做了以下补强：

### 5.1 主预测入口暴露增强结果
- `BoltPredictionResponse` / `FlangePredictionResponse` 新增字段：
  `model_id`、`model_version`（本次预测实际所用版本）、`diagnosis_summary`
  （随真实计算变化的动态文本）、`diagnosis_report`（结构化证据）、
  `prediction_id`（入库记录ID）、`review_task_id`（高等级自动建的复核任务ID）。
- [routes.py](../backend/app/api/routes.py) 的 `/predict/bolt`、`/predict/flange`
  已把这些字段透传到响应；[prediction_service.py](../backend/app/services/prediction_service.py)
  在结果里补齐 `prediction_id`。
- 效果：调用一次预测即可直接看到「用了哪个模型版本 + 为什么判这个等级 + 是否已建复核任务」。

### 5.2 历史预测的模型版本追溯
- `ModelRegistryService.get_prediction_trace(prediction_id)`：从
  `sci_abnormal_prediction` 取该次预测的 `model_id/model_version`，回连
  `sci_model_registry` 补全该版本的阶段/训练时间/指标。
- 新接口：`GET /registry/prediction/{prediction_id}`。

### 5.3 真实主链路集成测试（[test_integration_chain.py](../backend/tests/test_integration_chain.py)）
把内存 SQLite 绑定到全局 `db_manager`，**真实调用** `TrainingService.train_model`
→ `PredictionService.predict_bolt` → `ReviewService.submit_review`
→ `DiagnosisService.get_reports` → `ModelRegistryService.get_prediction_trace`，
覆盖 4 个用例，全部通过：
1. `test_full_chain`：训练登记版本 → 预测入库(带版本) → 自动建复核 → 提交结论(真异常)
   → 回查诊断报告 → 历史版本追溯
2. `test_predict_without_db`：**数据库降级**下预测仍返回、复核落内存、不崩
3. `test_rollback_keeps_history`：**版本回退后历史不串账**——老预测仍指向当时版本，
   回退只改「当前生效版本」，且 active 唯一
4. `test_batch_review_not_missed`：**批量预测下高等级不漏建复核**——复核任务数 == 高等级数

运行：
```bash
cd backend
python3 -m pytest tests/test_enhancements.py tests/test_integration_chain.py -v
# 预期 24 passed
```

> 关于 ML 内核依赖：集成测试优先用真实 torch/prophet；当环境缺这两个重型 wheel 时，
> 测试仅对「神经网络/时序预测」这一层注入轻量假内核，**真实的训练/预测/注册/复核/诊断/DB
> 编排代码仍全部执行**，因此主链路闭环是被真实覆盖的，而非跳过。生产环境装齐
> `requirements.txt` 后即走真实模型。

### 5.4 顺带修复的既有缺陷
- `training_service._load_bolt_training_data`：原先在 `with get_db()` 会话关闭后才读取
  ORM 实例属性，真实 DB 下会触发 DetachedInstance 错误导致训练数据「误判不足」。
  已改为**在会话内取出数值**并加 `db is None` 降级判断。
- `database.py` 主键类型改为 `BigInteger().with_variant(Integer, 'sqlite')`：
  生产 MySQL 仍是 `BIGINT`（DDL 不变），SQLite 下可正常自增，便于用内存库做真实集成验证。

### 5.5 本轮已知限制
- 若生产库是已存在的旧表，`sci_abnormal_prediction` 的新列
  （`model_id/model_version/risk_score`）需要执行一次 `ALTER TABLE` 或按更新后的
  `init.sql` 迁移；`create_tables()` 只新增表、不会给旧表补列。
- 版本追溯依赖预测时注册中心可用；若某次预测发生在数据库降级期间（`prediction_id` 为空），
  该次预测无法事后追溯，属预期行为。

---

## 六、第三轮补强（漏报回溯 + 分段分布监控 + 重训/回退/调阈值决策）

针对「输出漂移只看一周占比与均值、漏报只能从已建复核反推、抓不住真正没报出来但后来
出问题的样本」的反馈，本轮新增/升级如下。

### 6.1 漏报回溯机制（[false_negative_service.py](../backend/app/services/false_negative_service.py)）
从**正常/关注级**历史结果里主动回溯，用三类后验证据识别真实漏报
（这类样本当时没报高等级、不会有复核任务，旧机制抓不到）：
1. **复核/维修记录**：候选预测之后的后验窗口内，同节点出现被确认异常/维修完成/升级的复核；
2. **后续预测升级**：候选之后同节点后续预测升级到检查级及以上；
3. **历史状态回放**：用候选之后的真实数据回放重算判级，若「本应报警却当时判为正常/关注级」。

命中即标记漏报样本，可回流；并按漏报率决定优先级自动创建 `reason=false_negative`、
`recommended_action=retrain` 的重训任务。纯函数 `replay_should_alarm` /
`detect_escalation` / `summarize_backtrack` 便于单测。

### 6.2 分段分布输出漂移（drift_service 升级）
`analyze_output_drift` 之外新增 `analyze_output_drift_segmented`：
- **对比窗口**：当前窗口(默认7天) vs 历史基准窗口(默认30天)；
- **分段维度**：按 `node / line / shift / season`（班次按小时、季节按月份归属）；
- **比较内容**：不再只看高等级占比与平均置信度，而是比较
  **风险评分分位数(p10/p50/p90)偏移、置信度分层(低/中/高)分布距离(JS散度近似)、
  高等级占比变化、误报率变化、漏报率变化**；
- 纯函数 `compute_output_distribution` / `compare_distributions` 便于单测。

### 6.3 重训/回退/调阈值 决策引擎（`decide_action`）
把输入漂移 + 输出分布漂移 + FP/FN 趋势 + 版本指标回退，蒸馏成一个推荐动作：
- **rollback（回退版本）**：当前生效版本关键指标较历史最优明显下降（疑似新版本上线后变差）；
- **retrain（重训）**：输入数据分布达到重训级，或漏报率上升为主；
- **adjust_threshold（调阈值）**：仅输出分布明显变化(输入未漂移)，或误报率上升为主；
- **none**：无明显异常。

推荐动作 + 证据（分段信号、FP/FN 变化、指标回退幅度）直接**沉淀进重训任务 detail**，
算法组打开一条重训任务即可判断该重训、回退还是只调阈值。

### 6.4 回流样本整合
`ReviewService.get_feedback_samples` 的漏报不再只从已建复核反推 `escalated`，而是
整合两路来源：复核升级(`review_escalated`) + 漏报回溯(`backtrack`)，并给出分来源计数。

### 6.5 新增 API 与调度
- `GET /drift/output-distribution/{node_type}/{node_id}`：分段输出分布对比；
- `POST /drift/backtrack-fn`：触发漏报回溯（单节点同步 / 全量后台）；
- 漏报回溯已挂进每日漂移监控定时任务（同一 job 内顺带执行）。

### 6.6 配置（config.yaml）
- `drift_monitoring.output_drift` 扩展为分段分布监控（窗口/分段维度/班次/季节/
  风险分位点/置信度分层/各类阈值）；
- 新增 `drift_monitoring.decision` 决策策略阈值；
- 新增 `false_negative_backtrack` 段（后验窗口、证据开关、升级/回放判定码、
  自动重训、高漏报率阈值）。

### 6.7 顺带修复的可移植性问题
- drift/FN 服务中的时间过滤原用 MySQL 专有的 `DATE_SUB(NOW(), INTERVAL n DAY)`，
  已改为 **Python 计算 cutoff + 参数化 `create_time >= :cutoff`**，MySQL/SQLite 通用；
- 原始 SQL 取回的 `create_time` 在 SQLite 下是字符串，新增 `_as_dt()` 统一解析为
  `datetime`，避免后验窗口计算 `str + timedelta` 报错。

### 6.8 验证
```bash
cd backend
python3 -m pytest tests/test_enhancements.py tests/test_integration_chain.py \
                  tests/test_fn_and_distribution.py -q
# 预期 41 passed
```
[test_fn_and_distribution.py](../backend/tests/test_fn_and_distribution.py) 覆盖：
纯函数（回放/升级/汇总、分布计算/对比、决策四动作）+ 内存 DB 集成（后续升级/复核/回放
三路漏报识别、平稳无漏报、分段分布检出偏移、`analyze_node` 决策与证据落入重训任务）。

### 6.9 本轮已知限制
- 漏报回溯的「状态回放」用的是与训练标签一致的规则式判级（基于安全区间偏离），
  不是重新跑模型；它回答的是「按业务规则当时是否本应报警」，可能与真实模型判定略有差异，
  作为漏报召回信号足够，但不宜直接当作精确标签。
- 分段监控要求各分段样本量≥3 才做判定，历史数据太少的分段会被跳过（返回里不出现），
  属预期；产线/班次/季节的有效对比通常需要积累到一定天数。
- 误报率/漏报率依赖已回流的复核/回溯结论；标注覆盖不足时相应 delta 为 `null`，
  决策引擎会退化为主要依据分布偏移与输入漂移判断。
