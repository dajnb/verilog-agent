# 逐拍验证回归

本次只评估验证器。使用前一次实验中 Qwen3.7-Plus 直接根据原题生成的同一批 RTL，复用前五题的需求和接口快照，禁用 RTL 修复。直接生成实验中的旧测试台由模型编写，新测试台由 Python 生成。两种测试台都单独跑在官方参考实现上，以检查误报。

| 题号 | 设计 | 旧测试台对候选的判断 | 新验证器对候选的判断 | 主序列计划拍数 | 独立首拍探针数 | ScaleBench 等价性 |
|---|---|---|---|---:|---:|---|
| 1 | 只写一次寄存器 | 拒绝 | 通过 | 40 | 2 | 等价 |
| 6 | 并串移位寄存器 | 拒绝 | 通过 | 44 | 0 | 等价 |
| 15 | 可装载计数器 | 拒绝 | 通过 | 20 | 2 | 等价 |
| 16 | Mealy 状态机 | 通过 | 待确认 | 18 | 2 | 不等价 |
| 171 | 有符号乘法器 | 通过 | 通过 | 23 | 2 | 等价 |

- 使用真实模型生成两份逐拍规则和验证计划。调试时保留响应，最终复用这组响应重新执行 Icarus Verilog 和 Yosys，并对移位寄存器缺失的两条行为证据单独请求模型复核。开发中已见过这些题和失败信息，不属于独立测试集。
- 每份候选和参考实现的 SHA-256 均与上次使用 [ScaleBench 官方脚本](https://github.com/hkust-zhiyao/CorrectRTL/tree/83667827dd84b8b08a603dbc53d94ac2953b4779/ScaleBench) 评分的文件一致。等价性仅用于事后评估，不参与验证器决策。
- 旧测试台在 3 份官方参考实现上误报。新测试台在 5 份参考实现上均通过。第 1 题的原计划中多位数据始终为零，程序追加 20 拍变化激励。第 6 题没有复位端口，使用装载建立初态。
- 第 16 题候选在第二个独立探针中，复位有效且数据输入为 1，首拍输出为 X，参考输出为 1。验证器返回 `inconclusive`，在主序列之前停止。是否不等价由外部评分确认。
- 另一次重新请求全部验证计划的在线实验中，4 题遇到服务端拒绝请求，1 题在首拍检查暂停。表格反映固定响应回放结果，不能推断全新端到端生成的通过率。

## 运行

以下命令在仓库根目录运行。前两项不使用模型，最后一项从题面开始调用模型，重新生成候选和验证计划。新运行可能产生不同结果。

```bash
pytest -q tests/test_cycle_model.py tests/test_verification.py
verilog-agent prompt CycleSuite
verilog-agent batch benchmarks/scalebench15/tasks.jsonl --limit 5 --max-repairs 0
```

如已有自己的候选，可用 `verilog-agent run --auto-tb --spec spec.txt --top my_top --seed candidate.v --max-repairs 0` 固定 RTL。检查运行目录中的 `verification_quality.json`、`cycle_models.json` 和 `round-0/startup*.log`。模型响应、候选和外部评分文件未随仓库分发。
