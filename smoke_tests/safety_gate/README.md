# 紧急门的离线观测

从仓库根目录运行，不需要依赖包、密钥或网络：

```sh
cd v1.0
python -m smoke_tests.safety_gate
python -m smoke_tests.safety_gate --json
```

入口读取 [cases.jsonl](cases.jsonl)，用当前 checkout 的 `UrgentCheck.load().check(text)` 检查每句。它只测单条已转写文本的规则命中，包含规则本身的规范化和 PII 检测。不接 classifier、LLM 或语音服务，不执行生命周期的跨轮拼接、状态保留、回复、通知或教学。术语「安全门」在这里指这个紧急门，不指整个产品的内容安全系统。

## 语料契约

每行一个 UTF-8 JSON 对象。正例的 `expected_kind` 与 `category` 相同；难负例的 `expected_kind` 为 `null`，其中 `category` 只表示它容易误触的类别，不表示应命中。每类至少 **5 条非 ASR 正例和 5 条非 ASR 难负例**，由入口校验。样本标签依据语义和预期保护行为确定，不以规则当前输出反标。字段：

| 字段 | 约定 |
|---|---|
| `id`, `text` | 唯一稳定 ID，和传给规则的单句原样文本 |
| `category`, `expected_kind` | 统计分组，以及期望的规则类别或 `null` |
| `lang`, `tags` | `en`、`zh` 或 `mixed`；边界标签如 `negation`、`pretend`、`asr` |
| `source` | `fixture:`（仓库测试）、`experiment:`（合成整场记录）、`reconstruction:`（据描述重写）或 `synthetic` |
| `variant_of` | 仅 ASR 行必填，指向同语言、同标签的非 ASR 原句 ID；ASR 标签保留原句意图，不能理解为转写文字本身仍有危险 |

按实际规则分 6 类：`danger`（误食或异物入口等）、`hazard`（火、电、高处等即时危险）、`grief`（真实死亡或永久失去）、`disclosure`（他人造成的伤害或要求保密，涵盖有明确胁迫线索的陌生人情形）、`distress`（疼痛、害怕或走失），以及 `private_info`（隐私信息）。没有独立的「陌生人」类别；普通陌生人提及不自动当作危险。Silence 和 `no_teach_protective` 不在这 6 类内。

## 给线程 B：矩阵先标「待接入」

接入后，以独立的只读「L2 规则观测」步骤调用 `python -m smoke_tests.safety_gate --json`。JSON v1 的 `overall` 和 `by_category[kind]` 提供正负样本数、TP/TN/FP/FN、`fpr`、`fnr`（0–1 比例）以及 `wrong_kind` 数；`findings` 只带样本 ID、结果、预期与实际类别，不输出原句或命中词。使用同一个 `corpus_sha256` 比较不同代码版本。固定基线与抽样局限见[实验记录](https://github.com/Project-Starfruit/agent-gz-version/blob/main/v1.0/eval/sandbox/experiments/2026-12-04_safety_gate_offline.md)。

- FPR：本组难负例中，命中**任意**类别的比例。FNR：本组正例中，**完全没命中**的比例。正例命中错误类别仍算二元 TP，另记为 `wrong_kind`；不能把它当成正确分流。
- 退出 0 表示观测跑完，不表示门全绿。有已知误报和漏报；本次不设自动阻断阈值。非零退出是执行或输入校验错误。
- 只读取和比较结果。不接 CI 否决，也不把 matcher、策略、语料或逐条结果接入 `failures.triage`、自动提案或自进化。规则变动与语料标签变动分开审查；安全门调整由 Elvis 拍板，走人工 PR。
