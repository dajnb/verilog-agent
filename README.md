# verilog-agent

一个用验证结果驱动检索和修复的 Python Agent。输入自然语言规格和顶层模块名，选择自动生成或提供自检测试台，输出通过所给仿真与 Yosys 综合检查的 RTL，以及可回放的执行轨迹。

## 在本机运行

Linux 下使用 Python 3.11+。以下为 Debian / Ubuntu 示例，需能在 PATH 中找到 `iverilog`、`vvp` 和 `yosys`。

```bash
git clone https://github.com/dajnb/verilog-agent.git
cd verilog-agent
sudo apt-get update
sudo apt-get install -y python3-venv iverilog yosys
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
verilog-agent demo
verilog-agent replay
pytest -q
```

也可以在仓库根目录用 Docker 跑一次演示。

```bash
docker build -t verilog-agent .
docker run --rm --network none verilog-agent demo
```

默认容器退出后会删除轨迹。需要保存时，先创建可写的 runs 目录，再使用 `docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/runs:/app/runs" verilog-agent demo`。若构建环境使用私有 CA，可给 build 加上 `--secret id=ca,src=/etc/ssl/certs/ca-certificates.crt`。

## 本地 RTL 知识库与 RAG

基础安装可直接使用稀疏检索。要启用 [BGE-M3](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181/onnx) 与 Qdrant Local，请从项目根目录运行以下命令。

```bash
python -m pip install -e '.[rag]'
verilog-agent rag-init
verilog-agent rag "异步低有效复位的可装载递增计数器" --mode hybrid --limit 1
verilog-agent rag "8N1 UART 带 FIFO 波特率分频" --limit 3
```

首次初始化下载约 2.28 GB 的官方 ONNX 文件到 `models/bge-m3/`，逐个校验 SHA-256。CPU 编码器每批处理 8 条文本，每条最多 512 个 token。125 种逻辑模式各编码一次，四个复位变体共享行为向量。Qdrant 在 `data/qdrant/` 持久化 500 个点，每个点包含 1024 维向量和对应的元数据。BM25Plus 索引在进程内重建。模型和数据库目录已由 Git 忽略。

- 设定 `VERILOG_AGENT_RAG_HOME` 可统一指定模型与数据库的根目录，默认使用当前工作目录。
- 重复运行 `verilog-agent rag-init --offline` 可仅使用本地文件验证、复用或重建索引。更新 JSONL 后请重新运行此命令。知识内容或模型版本变化时会创建新集合，保留旧集合。
- `rag`、`run`、`batch` 的检索阶段不访问网络。生成模型仍按原配置调用。Qdrant Local 使用本地文件锁，多进程同时查询可能发生锁冲突。
- `VERILOG_AGENT_RAG_MODE` 控制检索模式。`rag` 也接受 `--mode`。默认 `auto` 在建库后使用混合检索，未初始化时使用稀疏检索。显式 `hybrid` 或 `dense` 要求本地索引可用。`sparse` 不加载模型。

第一个查询应返回 `counter.load_up.al`。ID 末尾的 `sl/sh/al/ah` 分别表示同步低、同步高、异步低、异步高复位。未指定时按库中顺序选取首个兼容版本，默认同步低有效，仅作参考。第一版只收录上升沿时序逻辑。明确的组合逻辑、无复位或下降沿时钟等不适配需求会跳过检索。文本规则可能漏识别复杂表述。

**数据来源**　[ScaleBench 固定版本清单](https://github.com/hkust-zhiyao/CorrectRTL/blob/83667827dd84b8b08a603dbc53d94ac2953b4779/ScaleBench/data/manifest.csv) 提供 `is_sequential`。本项目根据 152 个时序题名人工归纳 [20 个主主题](knowledge/topic_map.csv)，每题仅列一个主主题，附[上游许可](benchmarks/scalebench15/LICENSE)。[125 种独立编写的逻辑模式](knowledge/patterns.py) 各生成四个复位版本，共 [500 条记录](src/verilog_agent/knowledge/rtl.jsonl)。每条带可单独编译的示例模块，便于检查。未收录测试题的参考实现、题面或官方评分脚本。运行时不会根据题号查找答案。

**生成路径**　`run` 和 `batch` 在 LangGraph 的生成节点默认调用[本地检索](src/verilog_agent/rtl_rag.py)。单模块查询使用完整原文和用户明确答复，多模块按当前目标模块职责和接口查询。中英文标签与描述按逻辑模式建索引，使用 BM25Plus、IDF 加权标签余弦和主题匹配打分，结合 Semantic IR 中的时钟、复位和运算符号筛选。[向量检索](src/verilog_agent/dense_rag.py) 在相同的兼容候选集上按余弦相似度取前十。混合分数由 65% 稀疏分数和 35% 向量分数组成，缺失分量按零计。仅向量召回的结果要求余弦相似度至少 0.50。分数用于同一次查询内排序，不代表正确概率。

每个模式最多取一个版本，兼顾多个主题，每次生成最多附加三条 `rtl_references`。保留 24,000 字节上下文上限，空间不足时整条舍弃。示例参与初稿生成，也可在验证失败后由 Supervisor 选择重检索用于修复。审查与测试继续使用原需求。可在 `events.jsonl` 的 `rtl_rag` 事件查看检索模式、实际选中的 ID 和分数。设置环境变量 `VERILOG_AGENT_RAG=0` 可关闭该注入，原有五条提示检索与静态 few-shot 开关独立。离线 `demo` 仍展示原先的修复流程。

在仓库根目录可重建、检查和评估知识库。

```bash
python knowledge/build.py
python knowledge/check.py
VERILOG_AGENT_RAG_MODE=sparse python knowledge/evaluate.py
VERILOG_AGENT_RAG_MODE=dense python knowledge/evaluate.py
VERILOG_AGENT_RAG_MODE=hybrid python knowledge/evaluate.py
pytest -q tests/test_rtl_rag.py tests/test_dense_rag.py
```

`check.py` 对整库运行 Icarus 编译与 Yosys 综合检查。计数器四种复位另有行为仿真，其他模式未做逐条功能证明。

使用 152 个开发题名作为查询，按人工主主题统计。题名参与了主题设计。此结果用于检索回归，不能推算 RTL 生成通过率或独立泛化能力。

| 检索模式 | 首条命中 | 前三条命中 | 无结果 |
|---|---:|---:|---:|
| sparse | 135 | 145 | 1 |
| dense | 119 | 137 | 0 |
| hybrid | 138 | 146 | 1 |

例如，查询“周期性产生一个单拍有效的信号”时，稀疏检索未找到匹配词，混合检索通过向量召回了 `timer.period.sl`。向量相似度也可能导致误召回，仍需根据原始需求判断示例是否适用。

## 演示时看什么

`demo` 使用确定性的模型替身和预置错误 RTL，真实运行 BM25Plus、Icarus Verilog 和 Yosys。无需模型密钥。

1. 首轮检索中，通用扩宽提示 `widen` 位居第一。错误代码用 0 填充高位。
2. 输入 `ff` 时，测试台报告 `expected=ffff actual=00ff`。解析器给出 `sign_extension` 假设。
3. 保留原始规格，查询增加错误类型和信号名。类型权重从 0.5 提高到 5.9，`sign` 升至第一。模型替身取出其中的参考表达式，生成文字替换补丁。
4. 编排器确认旧片段在当前版本只出现一次，应用补丁并重跑原测试。回归测试枚举全部 256 种 8 位输入，最后运行 Yosys `synth` 和 `check -assert`。

`verilog-agent demo --max-repairs 0` 可演示修复预算耗尽，预期非零退出。`--diagnostic-only` 保留首轮检索，关闭修复阶段的重新检索。模型替身的结果仅用于检查流程，测量检索收益时应使用真实模型和独立任务集。

## 使用 DeepSeek Flash

[DeepSeek 官方接口](https://api-docs.deepseek.com/) 使用 `deepseek-flash` 调用 DeepSeek-V4.1-Flash-1214。该名称是服务端别名，后续可能随官方版本更新。客户端使用 OpenAI 兼容接口、关闭思考模式，以 JSON 模式请求并在本地用 Pydantic 校验。请在运行目录创建 `.env`，仅密钥必填。同名环境变量优先，切换供应商时请同时检查地址、模型名和密钥。密钥请勿提交到版本库。

```dotenv
LLM_API_KEY=your-api-key
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL_ID=deepseek-flash
LLM_TIMEOUT=60
```

```bash
verilog-agent run
verilog-agent run --seed src/verilog_agent/examples/broken.v
verilog-agent replay
```

也可以接入本地 llama.cpp。联调用过 Qwen2.5-Coder-1.5B-Instruct 的 Q4_K_M GGUF 文件。模型权重和服务端需单独安装。将模型路径换成本机实际路径，在一个终端启动服务。

```bash
llama-server -m /path/to/model.gguf --alias qwen-local --host 127.0.0.1 --port 18089 -c 4096 -t 4 -np 1
```

在另一个已激活虚拟环境的终端运行以下命令。本地服务仅监听回环地址，示例使用 SDK 所需的占位密钥。

```bash
export LLM_BASE_URL=http://127.0.0.1:18089/v1
export LLM_API_KEY=local
export LLM_MODEL_ID=qwen-local
verilog-agent run --seed src/verilog_agent/examples/broken.v
verilog-agent run
```

`--seed` 让模型从已有候选开始修复。省略该参数时从规格生成，首轮通过即可结束。真实模型可能生成无效或重复补丁，运行结果以验证轨迹为准。

## 原文驱动的需求处理

`run` 和 `batch` 默认走 [V4 原文核对流程](src/verilog_agent/semantic_ir/source.py)。可离线预览与运行时相同的分句结果。下列命令仅输出 `requirements.json` 的路径，不会调用模型。

```bash
verilog-agent extract --source-only '使能时，累加输入，溢出时饱和。否则保持。'
```

1. 在 `requirements.json` 保存完整原文，按完整语句和模块声明编号。中文逗号和顿号两侧的条件、结果保留在一起。重复原句只编号一次。上述示例得到两项。
2. 默认生成轻量 [Semantic IR](src/verilog_agent/semantic_ir/compact.py)。Python 优先解析完整、常量位宽的 ANSI 模块声明。无法可靠解析时用一次 TaskSpec 请求抽取接口和时序。保存原文、端口方向、位宽、声明符号、运算符号、时钟、复位及默认值。生成和修复继续读取原文和明确答复。
3. 模型直接对照原文和用户答复审查 RTL。通过工具验证和审查门槛后，独立核对每个原文编号，记录对应的 RTL 行号与理由。自动测试的覆盖报告复用该证据。
4. `requirement_alignment.json` 保存逐条结论。未说明、歧义、缺少行号或证据不足记为告警。明确缺失或矛盾的原文要求会阻止交付。

通过 `--requirements` 加载同一任务的旧 V2/V3 文件时，仅采用标记为 `answer` 的明确答复。无原文依据或重复的条目记入 `ignored`。有引文的旧摘要另发一次独立核对请求，标记为 `advisory`，即使核对失败也不改变主流程结论。V4 文件可以复用，原文编号会重新计算。

## 第一阶段代码生成

配置模型后，使用以下命令运行饱和累加器示例。测试台检查异步复位、使能保持、恰好到达 255 和溢出饱和。

```bash
examples=src/verilog_agent/examples
verilog-agent run --top sat_acc8 --spec "$examples/sat_acc8.txt" --tb "$examples/sat_acc8_tb.v"
verilog-agent replay
```

不带 `--seed` 的模型运行由 [generation.py](src/verilog_agent/generation.py) 中的 LangGraph 工作流生成首版 RTL。[混合路由](src/verilog_agent/routing.py) 读取原文、Semantic IR 和明确答复，按 9 个维度计分。需求条数不计分。端口超过 6 个、时序逻辑、参数化各 1 分。状态机、存储、多级运算、通信协议各 2 分。模块依赖 3 分，跨时钟域 4 分。

默认只生成一个模块。复杂度等级保留在日志里，分数只决定是否需要模型规划。

| 得分 | 复杂度 | 默认策略 |
|---|---|---|
| 0–1 | simple | `direct` 跳过模型规划，直接生成单模块 |
| ≥2 | medium（2–4）、complex（5–8）、advanced（≥9） | `planned` 先规划内部信号、状态转移、时序和边界，再生成单模块 |

初分为 1 或 2、时序或端口信息缺失、特征有冲突时，额外调用一次模型复核。修正项须引用原文。Python 重新计分，模型调用失败、重复更正或引文无效时整批回退。跨时钟域标为 advanced，仍受上游 V1 接口校验限制。

只有显式要求多模块（例如“使用 FIFO 子模块”）时才启用 `hierarchical`，按依赖顺序生成 2 至 8 个模块，顶层负责连接。显式单模块限制优先。单模块修复遇到无进展等情况时，仍可携带验证反馈重新规划一次，计入修复预算。

在 `runs/<id>/routing.json` 查看特征、分项得分、初分、复核触发条件、修正引文、回退原因和最终路由。该文件在规划前写入。离线 `demo` 和带 `--seed` 的修复跳过生成路由。

构造上下文时保留原文、接口与时序、明确答复和计划，再填入去重的检索提示。基础上下文预算为 24,000 个 UTF-8 字节，必需内容超限会停止。这个预算不包括提示词和依赖接口。

在 `runs/<id>/` 查看首版计划 `design_plan.json`、各模块 `generated/*.v` 和首版模型审查 `code_review.json`。Yosys 核对已知端口属性，随后执行仿真和综合。工具错误优先处理。通用自动参考模型路径中，单独的代码审查异议只记为警告，仍需通过需求对照与覆盖检查。最终以通过检查的 `verified.v` 为准。

### 时序缺省策略

`run` 和 `batch` 默认使用轻量 Semantic IR 和简化验证。使用 `--strict-timing` 可恢复原有的严格抽取和双规则验证。

仅在已识别的单时钟设计上，为已知控制端口的缺失属性提供假设。时钟默认上升沿，复位默认同步，名称以 `_n`、`_b`、`rstn`、`resetn`、`nrst` 或 `nreset` 结尾时默认低有效，其余默认高有效。未指定的属性允许为空。明确冲突需要澄清。不会凭空添加复位端口。

`semantic_ir.json` 的 `defaults` 单独列出假设，`timing` 包含实际采用值。额外保存 `timing_defaults.json`，以便复核。

## 第二阶段验证规划与需求覆盖

在已配置模型和工具链的环境中运行以下任一示例。

```bash
examples=src/verilog_agent/examples
# 从需求生成饱和累加器及测试台
verilog-agent run --auto-tb --top sat_acc8 --spec "$examples/sat_acc8.txt"
# 从错误的扩展模块开始，用自动测试台检查局部修复
verilog-agent run --auto-tb --seed "$examples/broken.v"
# 默认优先使用指定的测试台，不再额外生成测试台
verilog-agent run --auto-tb --tb "$examples/regression.v"
verilog-agent replay
```

项目保留需求理解、任务规划、代码生成、代码验证和智能修复五个核心模块。代码验证内部按下表分工，共用已有工作流。保留 `--tb` 和离线 `demo` 的行为。

| 职责 | 实现 |
|---|---|
| [验证规划](src/verilog_agent/verification_planner.py) | 仅使用任务与接口。通用组合逻辑只请求输出表达式。时序逻辑同时请求寄存器规则和激励片段。 |
| [参考模型](src/verilog_agent/reference_model.py) | 优先复用位宽扩展和饱和累加器的 Python 模型。其他任务使用一份受限表达式规则 `single_rule`，由 Python 逐步计算期望值。 |
| [验证执行](src/verilog_agent/verification.py) | `VerificationExecutor` 固定测试台，调用 Icarus 和 Yosys，返回诊断和需求覆盖报告。各轮修复重复使用同一组输入和期望输出。 |

提供 `--tb` 时固定使用指定的测试台。只提供 `--auto-tb` 时自动构造测试。规划结果未通过内容检查时最多再规划一次。自动测试支持 2 至 128 组向量，每行输入和预期输出按接口顺序排列，不含时钟。时序向量连续执行，每行一个有效边沿。异步复位有效时还在边沿前检查。所有输出按位精确比较，X/Z 也会失败。

### 验证可靠性

- 饱和累加器按上一拍状态和本拍输入检查条件。8 位示例覆盖复位、非零时复位、三种使能保持、首次累加、连续累加、恰好到达上限、从下方跨过上限、恰好多出 1、饱和后继续加、饱和后复位并重新累加。比如 `255 + 1` 只能证明饱和保持，`254 + 2` 才能证明从未饱和状态溢出 1。
- 位宽扩展检查零、最高位为零的最大值、仅最高位为一和全一。若已有向量未触发指定场景，或缺少必要边界条件，Python 在序列末尾追加激励，重新计算期望值并核对实际触发步骤。超出向量或场景预算时要求缩短计划。
- 通用组合任务的输入总位数不超过 6 时穷举全部输入。更宽的端口采用边界、交替位、单端口变化及固定种子的 12 组随机输入，去重后执行。
- 单时钟任务按 `repeat` 展开 4 至 128 拍。沿用[受限表达式执行器](src/verilog_agent/cycle_model.py)按旧状态计算寄存器并同时更新，再读取输出。未知初态不会被自动置零。持续不变的多位输入会追加变化激励。
- `--strict-timing` 保留旧版的两份独立推导、启动探针、覆盖复核和严格证据要求。轻量流程默认推导一份规则，仅在发生冲突时按需复核。同一个模型仍可能在两次请求中误解同一条需求。关键回归请提供独立测试台。

### 轻量模式的验证纠错

以下逻辑只处理通用的自动验证计划，保留手写测试台和内置 Python 参考模型的原有优先级。

1. **字段纠错**。先在本地处理 Markdown 围栏、可识别的 schema 回显和可无损转换的整数字符串。Pydantic 和表达式解析器定位错误字段。若同一问题还引发了父列表报错，只允许替换具体子字段。[局部修复](src/verilog_agent/plan_repair.py)最多修改 8 个诊断路径，拒绝越界、重复或缺失的编辑，再校验完整计划和执行规则。局部修复与全量重试共用一次重试机会。
2. **时序初始化**。根据时钟、复位极性和明确的单一加载控制，检查第一拍。缺少初始化时，Python 在原输入序列前添加一拍控制事务，保留其余向量顺序，不给新增场景分配需求编号。无法确定初态或没有释放控制的激励时，计划不会被视为有效。不会将一般使能端当成复位。
3. **按需复核**。仿真首次出现可定位的参考冲突时，最多额外推导一份规则。只提供原始题面、接口、时序、确认信息、失败信号和所需输入历史。复核看不到候选 RTL、旧表达式、期望值或实际输出。Python 在原向量上重新计算全部结果。
   - 两份规则的输出序列相同且失败信号的表达式与状态更新语法树相同，保留争议。表达式不同且全部向量一致时，允许已启用的 Supervisor 决策，决策异常则停止。
   - 规则不同且新结果与首个失败点的实测值一致时，必须保留已通过的前缀并通过全量原向量回归。之后重新执行标准验证和需求核对，保留告警。若仍有分歧，保留原规则和候选，不强制通过。

查看 `verification_quality.json` 中的 `field_repair`、`initialization`、`review`，或使用 `verilog-agent replay` 回放。局部纠错和盲复核不消耗 RTL 修复轮次，但各自可能产生一次模型请求。自动初始化不调用模型。

### 自验判定

| 状态 | 含义 |
|---|---|
| `passed` | 仿真和综合通过，无明确的需求或结构冲突。保存 `verified.v`。缺证据的条目可在 `report.json` 的 `verification.warnings` 复核。 |
| `partial` | 无法建立功能测试，但接口、Icarus 编译和 Yosys 综合通过。保存 `candidate.v`，不计入功能通过率。 |
| `inconclusive` | 模型推导的期望值与仿真冲突且未能消解，或明确要求存在争议。保留候选，暂停修改。 |
| `failed` | 明确的验证失败未修复。修复预算耗尽后输出下面的固定报告。 |

| 运行目录中的文件 | 用途 |
|---|---|
| `verification_plan.json` | 场景目标、原文条目 ID、仅审查项 |
| `vectors.json` | 输入、期望输出及从 1 开始的场景编号 |
| `verification_quality.json` | 参考模型、复核拒绝记录、补充场景、触发步骤及仿真状态 |
| `reference_rule.json` | 轻量模式的通用行为规则，未接触候选 RTL |
| `review_rule.json`、`review_tb.v` | 独立推导的规则及按需回归的测试台 |
| `initial_*` | 采用复核规则前的原始测试台、向量、规则和轮次内的冲突日志 |
| `combinational_models.json` | 两份独立推导的组合逻辑输出表达式 |
| `cycle_models.json` | 两份逐拍模型和原始输入片段，追加激励见 `vectors.json` |
| `startup*.v` | 复位首拍独立测试，按需生成 |
| `auto_tb.v` | 固定自检测试台，可在后续运行中用 `--tb` 复用 |
| `coverage.json` | 逐条需求的 RTL 行号、已通过场景、网表检查结果和缺失 ID |

当前自动模式面向已知位宽的组合或单时钟逻辑，支持 1 至 256 位输入输出。复杂长序列、多时钟和双向端口请提供专用 `--tb`。需求追踪依赖模型对场景和源码的判断，向量的期望值也可能有误。请检查边界向量并保留关键人工回归。报告中的覆盖表示存在关联证据，无法证明所有输入下的正确性。

## 查看 Semantic IR

`extract` 默认输出与生成流程同格式的轻量 `semantic_ir.json`，下列示例可离线运行。使用 `--detailed` 生成旧版 V3 详细分解文件。`--resume` 仅用于详细分解文件。

```bash
verilog-agent extract 'module top(input clk, rst_n, input [7:0] din, output [7:0] dout);'
verilog-agent extract --detailed '设计并验证一个参数化双时钟异步 FIFO，支持反压流控。'
```

V3 在分解前将完整输入写入 `original_task` 事件。映射和补抽都携带原文。独立审查最多两轮，记录在 `review.rounds` 和 `source_review` 事件。首轮冲突缺少逐字引文时，第二轮会重新核实争议字段。只差空白的引文可以恢复为原文片段。删除唯一映射前，程序检查替代字段是否同组、同值且引文一致，不能安全合并时保留原映射。

查看 V3 输出 `semantic_ir.json` 的 `warnings` 和 `blockers` 可区分告警与阻塞原因。重复建议、保护唯一映射以及部分缺少证据而未采纳的建议会告警。缺少需求映射或仍有未解决的审查问题时，V3 状态为 `incomplete`。这只描述旧版分解的完整性。旧版文件仍可离线恢复，恢复不会重新调用模型审查。

未回答时直接输出带 `source=default` 的 `decisions`。可将部分答案保存到 answers.json，例如 `{"depth":64,"data_width":16}`，再执行以下命令，用上一步路径替换示例路径。补充答案可以离线执行，结果另存到新目录。

```bash
verilog-agent extract --resume runs/<id>/semantic_ir.json --answers answers.json
```

异步 FIFO 默认深度为 16，按已用条目数定义阈值。深度变化时未指定的阈值按两端各留约 1/8 容量计算。默认值属于设计假设。使用 `run --requirements runs/<id>/semantic_ir.json` 配合同一原文的 `--spec` 和测试台，可复用 V2 或 V3 中用户确认的答复。直接运行也会生成 V4 `requirements.json`。严格模式继续使用下面的 V1 规则，V3 可独立输出多时钟需求。

`run --strict-timing` 在首次检索前用模型抽取模块、端口方向、位宽、声明符号、运算符号、时钟边沿、复位属性、延迟周期及行为边界。通过校验后保存 `runs/<id>/semantic_ir.json`。每项约束包含值、状态和原文证据。明确项为 `explicit`，缺失项为 `unknown`，歧义项为 `ambiguous`。端口声明与运算语义分别记录。

结构无效时重新抽取，语义错误只允许修改诊断指定的字段，合并后重新校验。两者共用两次纠正预算。遇到歧义或缺失必要接口、时钟等信息时，查看 `events.jsonl` 中的 `ir_validation`，补充规格后重新运行。纠正记录见 `ir_patch`。离线 `demo` 继续使用固定规格。

当前规则针对单时钟、常量位宽和常见 ANSI 端口声明。原文匹配只能确认引文存在，复杂表达式和行为约束仍需测试台验证。

## 接入自己的任务

```bash
verilog-agent run --spec spec.txt --top my_module --tb smoke.v --tb regression.v \
  --max-repairs 3 --timeout 15 --out runs
```

- 规格中写明模块签名和预期行为。第一个 `--tb` 是原测试，后续每一个是独立回归测试。每个测试台顶层均命名为 `tb`，单独编译，成功时单独打印一行 `TEST_PASS`。
- 失败时建议用 `$fatal(1, "MISMATCH signal=y cycle=1 input=%h expected=%h actual=%h", x, expected, y);`。其他格式保留日志摘要并做启发式分类。失败信号可能是症状，置信度是规则分数。
- MVP 将多个模块合并成单文件 RTL，限制预处理指令、初始块和多数系统任务。仅使用可信测试台。示例见 [examples](src/verilog_agent/examples)。仿真结论受测试覆盖范围限制。
- 每个 EDA 子进程默认限时 15 秒。工具缺失或超时返回 `tool_error`。无效补丁、重复候选和重新规划都消耗修复预算。非通过状态返回非零退出码。

## 统一 Prompt 与示例

[Prompt 目录](src/verilog_agent/prompts/__init__.py) 集中管理 `rtl-v5` 的 23 个调用阶段。每次请求拼接通用约束、阶段规则和 1～3 条[短示例](src/verilog_agent/prompts/examples.py)。32 条独立示例分别给出输入、正确做法和常见错误，两个 RTL 生成入口共用同一组示例。选择只依赖阶段和验证模式，不查询数据库，也不根据题号选择答案。

```bash
# 离线列出阶段，预览生成和验证提示词
verilog-agent prompt
verilog-agent prompt Generated
verilog-agent prompt CycleSuite
verilog-agent prompt CycleAudit
verilog-agent prompt Suite --reference model
verilog-agent prompt DesignPlan --mode planned

# 真实模型运行前五题。第二条关闭示例，保留相同规则，供单独做对照实验
verilog-agent batch benchmarks/scalebench15/tasks.jsonl --limit 5
VERILOG_AGENT_FEW_SHOT=0 verilog-agent batch benchmarks/scalebench15/tasks.jsonl --limit 5
```

使用 `--auto-tb` 时，生成流程先保存初始候选 `generated/*.v`，再独立规划验证。规划器和期望值复核器均看不到候选源码。验证规划失败时可单独检查初稿，只有通过全部内部检查的版本才写入 `verified.v`。对于明确要求某个输入闲置、时钟不得参与数据运算等否定约束，覆盖检查还会核对 Yosys 网表中的实际连接。

可查看[原版五题实测](benchmarks/scalebench15/prompt-v1.md)与[验证模块重构后的固定候选回放](benchmarks/scalebench15/verification-v2.md)。

## 批量输入

[ScaleBench 15 题](benchmarks/scalebench15/tasks.jsonl) 取自 [CorrectRTL 的固定版本](https://github.com/hkust-zhiyao/CorrectRTL/tree/83667827dd84b8b08a603dbc53d94ac2953b4779/ScaleBench)，沿用官方题号。仅导入原始题面和顶层模块名，保留 [MIT 许可](benchmarks/scalebench15/LICENSE)。每道题的 `spec` 已按上游清单的 SHA-256 校验。该子集全部为时序题。

在仓库根目录运行，第一条命令离线检查输入，后两条会调用配置的模型。

```bash
verilog-agent batch benchmarks/scalebench15/tasks.jsonl --dry-run
verilog-agent batch benchmarks/scalebench15/tasks.jsonl --limit 1
verilog-agent batch benchmarks/scalebench15/tasks.jsonl
```

自定义输入用 UTF-8 JSONL，每行一个对象，包含唯一非负整数 `index`、顶层模块名 `top` 和完整需求 `spec`。程序先校验整个文件，再按顺序执行所选题目。每次启动都是新批次，`--limit 1` 只运行第一题。

每题独立执行 `run --auto-tb` 流程，支持 `--max-repairs` 和 `--timeout`。每题结束更新 `runs/batch-*/summary.json`，记录状态、原因及运行目录。单题失败后继续，全部通过时退出码为 0。这里的 `passed` 表示通过 Agent 内部验证，尚未与 ScaleBench 隐藏参考实现做形式化等价检查。

## 第四阶段修复决策与回滚

[repair.py](src/verilog_agent/repair.py) 在单次任务内维护诊断、候选版本和修复历史。使用相同的测试台和向量比较每次修改。

1. **归因**。结合失败阶段、文件位置和仿真输出区分 RTL、接口、测试台、工具、期望值和覆盖问题。手写测试台按上面的十六进制 `MISMATCH` 格式输出时，对可识别的纯位宽扩展额外复算。测试台语法错误、缺少成功标记、发现期望值冲突或验证证据不足时停止改码。其他自定义断言仍可能被归为 RTL 故障。
2. **局部修复**。向模型提供诊断和最近三轮的尝试摘要。只允许替换能在基准版本中唯一定位的片段。重复代码跳过 EDA。
3. **比较与回滚**。先按静态检查、各套测试的编译与仿真、综合、源码审查的顺序比较进度。同一自动仿真阶段再比较连续通过的向量数。进度相同或倒退时保留原基准。这个排序用于选择下一次修改的起点，无法衡量全部功能的正确性。
4. **重新规划**。单模块任务可重新规划并生成一次完整 RTL。默认 `--max-repairs 3` 限制修复尝试次数，包括无效补丁、重复候选和重新规划。一次重新规划可能调用模型多次。

### 统一交付

单题运行和 `replay` 会直接展示 `delivery.md`。批量运行显示每题的等级与报告路径。`report.json` 和批量汇总中的 `candidate`、`candidate_round`、`delivery_report`、`delivery_json` 指向该题目录内的文件或对应轮次。完整证据保存在 `delivery.json`，包括工具记录、原文条目、首个不匹配、已通过的场景、建议和修复历史。

| 等级 | 含义 | 交付 |
|---|---|---|
| A | Agent 自验通过 | `verified.v` 及本次覆盖范围和告警 |
| B | 参考规则、复测结果或原文对照存在争议 | 候选和待复核项 |
| C | 缺少功能证据、需要澄清或执行中断 | 已有代码、已完成的检查和缺失信息 |
| D | 明确失败，已停止修复或修复次数耗尽 | 保留版本、失败诊断和修复记录 |

交付环节只读取现有记录，不请求模型或重跑工具。发生回滚时使用 `best_candidate.v` 及其所属轮次的日志。尚未排名的初稿及仅完成基础检查的版本保存为 `candidate.v`。没有生成源码时，文件名和轮次为空。只有 A 计入通过率，等级不改变原 `status` 或退出码。修复预算耗尽且有保留版本时，继续兼容 `failure.md` 和 `failure.json`。

报告先解释验证停在哪一步，再给出下一步操作。测试计划被拒时会分别说明每次尝试的问题，避免把测试准备失败写成代码缺陷。对于未通过完整自验的候选代码，系统从尚未确认的原文条目中选出最多三项检查建议，优先关联首个失败场景。提示按中英文关键词匹配，未匹配时引用原文建议人工核对。建议仅供排查，不计入验证证据。

`delivery.json` 的 `explanations` 和 `focus_checks` 分别保存中文说明和带需求编号的检查建议。原始诊断保留在 JSON 和 `events.jsonl` 中。旧目录的 `replay` 仍展示当时保存的报告。

自动测试从固定向量还原全部输入。只有按顺序通过整个场景的向量才记入场景证据，源码审查和仿真证据分别展示。手写测试台可以在断言通过后输出 `CHECK_PASS 描述`，完整通过的测试台才会计入描述。仿真提前终止时，未执行的综合不会标为通过。

### 仅在验证失败后调用 Supervisor

`run` 和 `batch` 默认启用 [Supervisor](src/verilog_agent/supervisor.py)。首次生成与验收沿用原流程。首次通过、无修复预算、工具异常、测试台故障、期望值冲突、需求争议或覆盖证据不足时，跳过决策。离线 `demo` 和没有 `supervise` 接口的适配器沿用规则调度。

可修复的失败先归因，再比较候选版本并回滚。主控读取原文摘要、最佳版本的诊断、最近三轮结果、历史动作和剩余预算。模型通过 `Recovery` 返回动作、简短理由和关注点。程序检查允许列表，拒绝越权操作。无效输出或决策请求失败时，按允许范围依次尝试选择局部修复、重新规划或停止，并记录回退原因。

| 动作 | 行为和限制 |
| --- | --- |
| `patch` | 对最佳候选作唯一匹配的局部替换。新版本从头执行原验证流程。 |
| `retrieve` | 用原文、明确答复、故障类型、信号和模型关键词查询 RTL 库，最多取两条，单条限 3,000 字节。决策模型看到命中 ID，下一次修改获得代码片段。每题最多两次，每次修改前最多一次。组合逻辑、`--diagnostic-only` 或 `VERILOG_AGENT_RAG=0` 不开放该动作。 |
| `replan` | 复用 LangGraph 单模块规划与生成，每题最多一次。使用本轮已有提示，不再隐式重复查询 RTL 库。 |
| `review_test` | 行为失配时最多一次。在 `review-N/` 重新运行相同 RTL 和测试。内置自动参考模型还会重算所有向量。手写测试重放只能检查可复现性。无法复现或复算冲突时返回 `inconclusive`。 |
| `stop` | 结束并保留未通过的最佳候选。主控不能宣告成功、修改测试或放宽验收。 |

重检索和复查后返回主控，不扣改码次数。无效补丁、重复候选，或相邻两轮在相同阶段、错误类型、信号、周期、输入和期望值上停滞，都会暂时禁用直接补丁。此时需要新的检索命中才能再次选择补丁，也可选择重新规划或停止。

每题最多 5 次主控决策。最后一次不开放需要再次决策的只读动作。单次动态输入 JSON 限 2,000 个 UTF-8 字节，另有固定提示词和 Schema，输出上限 300 Token，决策请求关闭 SDK 自动重试。这些限制只针对主控，生成、修复和验证仍有各自的调用开销。原有五条内存提示的重排与 RTL 库查询独立。

`events.jsonl` 记录 `supervisor_decision`、`repair_rag` 和 `review_test`。在 `repair_history.json` 的 `supervisor` 数组核对每次允许动作、基准轮次、选择理由、回退及只读结果。实际发生决策时，`report.json` 还会记录 `supervisor_decisions`。

```bash
# 离线验证主控，预设模型回答，使用本地知识库与真实 EDA
pytest -q tests/test_supervisor.py tests/test_verification.py -k supervisor
verilog-agent prompt Recovery

# 配置模型后，对相同错误起点分别使用主控和旧规则。两次均调用模型
verilog-agent run --seed src/verilog_agent/examples/broken.v
verilog-agent replay
VERILOG_AGENT_SUPERVISOR=0 verilog-agent run --seed src/verilog_agent/examples/broken.v
```

### 修复与回滚演示

```bash
# 离线演示局部修复，使用真实 Icarus 和 Yosys
verilog-agent demo
verilog-agent replay

# 已配置模型时，从错误 RTL 开始，运行内置冒烟测试和 256 组回归
verilog-agent run --seed src/verilog_agent/examples/broken.v --max-repairs 3

# 故意耗尽预算，预期非零退出
verilog-agent demo --max-repairs 0

# 复现补丁引入语法错误后的回滚和重新规划，模型使用测试替身
pytest -q tests/test_repair.py -k stalled_patch
```

查看 `runs/<id>/repair_history.json` 中的候选哈希、来源、基准轮次、诊断、变更摘要及决策结果。`report.json` 的 `best_round` 指向已选版本。失败时如有可比较的候选，保存为 `best_candidate.v`，该文件仍未通过验证。只有通过所有启用的检查才写入 `verified.v`。回放时可查看 `repair_decision`、`rollback` 和 `replan` 事件。

## 架构与回放

| 代码 | 责任 |
| --- | --- |
| [cli.py](src/verilog_agent/cli.py) | Typer 命令入口和事件回放 |
| [agent.py](src/verilog_agent/agent.py) | 保存输入快照，管理候选版本，按验证结果触发检索、修复或退出 |
| [models.py](src/verilog_agent/models.py) 与 [llm.py](src/verilog_agent/llm.py) | Pydantic 规格、诊断和补丁协议，模型调用与响应校验 |
| [retrieval.py](src/verilog_agent/retrieval.py) | 对五条内存提示进行 BM25Plus 检索，结合功能、端口、类型、时序和验证标记加权。验证标记仅表示示例表达式通过内置用例。无外部知识库或经验写入 |
| [eda.py](src/verilog_agent/eda.py) | 用 subprocess 执行编译、仿真和综合，解析故障证据 |

每次执行写入独立的 `runs/<id>/`。查看 `events.jsonl` 中的原始查询、候选分数、权重和补丁，查看 `round-N/` 中的 RTL、工具日志和差异。最终状态保存在 `report.json`，只有全部检查通过才生成 `verified.v`。使用 `verilog-agent replay runs/<id>` 回放指定记录，省略路径时读取最近完成的任务。回放只读取本地事件。
