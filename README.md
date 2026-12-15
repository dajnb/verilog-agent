# verilog-agent

一个用验证结果驱动检索和修复的 Python Agent。输入自然语言规格、顶层模块名和自检测试台，输出通过所给仿真与 Yosys 综合检查的 RTL，以及可回放的执行轨迹。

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

## 演示时看什么

`demo` 使用确定性的模型替身和预置错误 RTL，真实运行 BM25Plus、Icarus Verilog 和 Yosys。无需模型密钥。

1. 首轮检索中，通用扩宽提示 `widen` 位居第一。错误代码用 0 填充高位。
2. 输入 `ff` 时，测试台报告 `expected=ffff actual=00ff`。解析器给出 `sign_extension` 假设。
3. 保留原始规格，查询增加错误类型和信号名。类型权重从 0.5 提高到 5.9，`sign` 升至第一。模型替身取出其中的参考表达式，生成文字替换补丁。
4. 编排器确认旧片段在当前版本只出现一次，应用补丁并重跑原测试。回归测试枚举全部 256 种 8 位输入，最后运行 Yosys `synth` 和 `check -assert`。

`verilog-agent demo --max-repairs 0` 可演示修复预算耗尽，预期非零退出。`--diagnostic-only` 保留首轮检索，关闭修复阶段的重新检索。模型替身的结果仅用于检查流程，测量检索收益时应使用真实模型和独立任务集。

## 使用阿里云 qwen3.7-plus

`run` 默认使用 `qwen3.7-plus`，通过 OpenAI 兼容接口调用阿里云模型。请在运行目录创建 `.env`，填入自己的密钥和工作空间地址。模型名和超时可省略。同名环境变量优先。

```dotenv
LLM_API_KEY=your-api-key
LLM_BASE_URL=https://<workspace-id>.cn-beijing.maas.aliyuncs.com/compatible-mode/v1
LLM_MODEL_ID=qwen3.7-plus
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

## 第一阶段代码生成

配置模型后，使用以下命令运行饱和累加器示例。测试台检查异步复位、使能保持、恰好到达 255 和溢出饱和。

```bash
examples=src/verilog_agent/examples
verilog-agent run --top sat_acc8 --spec "$examples/sat_acc8.txt" --tb "$examples/sat_acc8_tb.v"
verilog-agent replay
```

不带 `--seed` 的模型运行由 [generation.py](src/verilog_agent/generation.py) 中的 LangGraph 工作流生成首版 RTL。[混合路由](src/verilog_agent/routing.py) 读取原文、Semantic IR 和澄清决策，按 10 个维度计分。原子需求 10 至 19 条计 1 分，20 条及以上计 2 分。端口超过 6 个、时序逻辑、参数化各 1 分。状态机、存储、多级运算、通信协议各 2 分。模块依赖 3 分，跨时钟域 4 分。

| 得分 | 复杂度 | 默认策略 |
|---|---|---|
| 0–1 | simple | `direct` 直接生成 |
| 2–4 | medium | `planned` 先规划一个模块 |
| 5–8 | complex | `adaptive` 由规划器选择单模块或拆分，查看 `design_plan` 事件的实际模式 |
| ≥9 | advanced | `hierarchical` 按依赖顺序生成 2 至 8 个模块 |

初分为 1、2、4、5、8、9，缺少时序或端口信息，或检测到特征冲突时，额外调用一次模型复核特征。修正项必须引用需求原文。Python 重新计分，模型调用失败、重复更正或引文无效时整批回退。分数为启发式估计。跨时钟域按 advanced 处理，明确要求子模块至少按 complex 分层生成。显式单模块限制优先。多时钟任务仍受上游 V1 接口校验限制。

在 `runs/<id>/routing.json` 查看特征、分项得分、初分、复核触发条件、修正引文、回退原因和最终路由。该文件在规划前写入。离线 `demo` 和带 `--seed` 的修复跳过生成路由。

构造上下文时保留原文、接口、需求摘要、澄清决策和计划，再填入去重的检索提示。基础上下文预算为 24,000 个 UTF-8 字节，必需内容超限会停止。这个预算不包括提示词和依赖接口。

在 `runs/<id>/` 查看首版计划 `design_plan.json`、各模块 `generated/*.v` 和首版模型审查 `code_review.json`。Yosys 核对已知端口属性，随后执行仿真和综合。工具错误优先处理，工具通过后仍存在的模型审查错误会触发局部修复，警告不阻塞。最终以通过检查的 `verified.v` 为准。

## 查看 Semantic IR

直接从文本提取 V3 需求，免测试台。命令输出问题、默认值及 JSON 路径。

```bash
verilog-agent extract '设计并验证一个参数化双时钟异步 FIFO，支持反压流控、可编程几乎满/几乎空阈值、溢出/下溢统计和跨时钟域安全同步。'
```

模型先分解原子需求，程序用原文子句和已知硬件术语补漏，再映射至参数、时钟域、功能、CDC 等字段。每项保留引文和目标路径。缺少映射时只重试未覆盖编号，最多两次。`coverage` 统计已识别需求到字段的映射，无法证明全部语义正确。遗漏仍存在时状态为 `incomplete`。

V3 在分解前将完整输入写入 `original_task` 事件。每次映射和补抽都携带原文。独立审查只读取原文与精简字段，最多两轮，差异记录在 `review.rounds` 和 `source_review` 事件。审查可以补充、修正或移除字段。新增和修正必须提供原文引文。冲突或未应用的修改会标记为 `incomplete`，请核对 `review.unresolved` 后补充原文重新执行。最后一轮应用的修改可在日志中检查。旧版文件仍可离线恢复，恢复不会重新调用模型审查。

未回答时直接输出带 `source=default` 的 `decisions`。可将部分答案保存到 answers.json，例如 `{"depth":64,"data_width":16}`，再执行以下命令，用上一步路径替换示例路径。补充答案可以离线执行，结果另存到新目录。

```bash
verilog-agent extract --resume runs/<id>/semantic_ir.json --answers answers.json
```

异步 FIFO 默认深度为 16，按已用条目数定义阈值。深度变化时未指定的阈值按两端各留约 1/8 容量计算。默认值属于设计假设。使用 `run --requirements runs/<id>/semantic_ir.json` 配合同一原文的 `--spec` 和测试台，可复用 V2 或 V3 结果；直接运行也会生成 `requirements.json`。后续端口级检查仍使用下面的 V1 规则，V3 可独立输出多时钟需求。

`run` 在首次检索前用模型抽取模块、端口方向、位宽、声明符号、运算符号、时钟边沿、复位属性、延迟周期及行为边界。通过校验后保存 `runs/<id>/semantic_ir.json`。每项约束包含值、状态和原文证据。明确项为 `explicit`，缺失项为 `unknown`，歧义项为 `ambiguous`。端口声明与运算语义分别记录。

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
- 每个 EDA 子进程默认限时 15 秒。工具缺失或超时返回 `tool_error`。连续出现相同代码、补丁无法唯一匹配、用尽修复预算时停止，非通过状态返回非零退出码。

## 架构与回放

| 代码 | 责任 |
| --- | --- |
| [cli.py](src/verilog_agent/cli.py) | Typer 命令入口和事件回放 |
| [agent.py](src/verilog_agent/agent.py) | 保存输入快照，管理候选版本，按验证结果触发检索、修复或退出 |
| [models.py](src/verilog_agent/models.py) 与 [llm.py](src/verilog_agent/llm.py) | Pydantic 规格、诊断和补丁协议，模型调用与响应校验 |
| [retrieval.py](src/verilog_agent/retrieval.py) | 对五条内存提示进行 BM25Plus 检索，结合功能、端口、类型、时序和验证标记加权。验证标记仅表示示例表达式通过内置用例。无外部知识库或经验写入 |
| [eda.py](src/verilog_agent/eda.py) | 用 subprocess 执行编译、仿真和综合，解析故障证据 |

每次执行写入独立的 `runs/<id>/`。查看 `events.jsonl` 中的原始查询、候选分数、权重和补丁，查看 `round-N/` 中的 RTL、工具日志和差异。最终状态保存在 `report.json`，只有全部检查通过才生成 `verified.v`。使用 `verilog-agent replay runs/<id>` 回放指定记录，省略路径时读取最近完成的任务。回放只读取本地事件。
