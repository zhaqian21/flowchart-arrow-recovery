# 首批 60 张的首次推理与 CPU 旧版结果

60 张原图各推理一次。首次输出有 58 张通过 SVG 校验，冻结的 CPU 旧版在其中 57 张上运行成功。另存的 3 张修复版也已完成 CPU 处理，因此每张图都有可查看的 SVG 和旧版输出。逐图清单记录每份输出使用的输入、文件路径和运行记录。[60 张结果清单](primary-60-results.csv)

| 来源 | 首批图数 | 首次 SVG 有效 | 冻结旧版完成 | 错接源端点的改接机会 |
| --- | ---: | ---: | ---: | ---: |
| FlowGen Graphviz | 20 | 20 | 20 | 1 |
| FlowGen Mermaid | 10 | 10 | 9 | 0 |
| FlowGen PlantUML | 10 | 8 | 8 | 1 |
| FlowVQA | 20 | 20 | 20 | 0 |
| 合计 | 60 | 58 | 57 | 2 |

## 逐边核查与备用集决定

在完成处理的 57 张上，旧版从 56 条候选路径中写入 4 条补线，47 条未确定方向，5 条被判为重复。对照首次 SVG 和原图，4 条补线中有 2 条起点正确，另外 2 条满足冻结协议中的改接条件。每条机会都对应一条遗漏的可见有向边，且真实的起点和终点都出现在预测 SVG 中。[逐边记录](primary-baseline/edge-review.csv) · [冻结协议](../independent-validation/evaluation-protocol.md)

- **Graphviz 191** 的旧版补线在交叉处换线。原图从右上方的 Display Advertising 指向左下方的 Video Advertising，旧版从右下方的 A or B Testing for Ads 出发。[原图与预测对照](primary-baseline/review-views/8ffa8410f9-0.png)
- **PlantUML 283** 的旧版补线从 Presentation Skills 穿过汇合圆点 M1，直接连到 Political Feasibility Assessment。参考边以 M1 为起点。预测 SVG 绘制了圆点，但旧版节点解析器遗漏了这个无文字节点。[原图与预测对照](primary-baseline/review-views/da6c060197-0.png)

本轮采用一次 AI 辅助空间核查。按预先设定的门槛，可改接机会少于 20 条时启用整批备用集。已在运行新版端点搜索前登记启用原名单上的 60 张备用图，并核验了这 60 张原图的哈希。记录时备用推理尚未开始，新版实际接回多少条仍待评测。[备用集决定](primary-baseline/reserve-decision.json) · [备用名单](primary-baseline/activated-reserve.json)

## 3 张事后修复

| 样本 | 修复内容 | 修复版 CPU 旧版结果 |
| --- | --- | --- |
| [Mermaid 168](invalid-svg-repaired/mermaid_168.svg) | 首次输出 XML 有效，第 726 行的路径末尾有一个孤立坐标 `860`，导致冻结旧版解析失败。删除该值，保留 361 个完整坐标点。 | [0 条候选，新增 0 条](invalid-svg-repaired/mermaid_168.cpu-check.json) |
| [PlantUML 150](invalid-svg-repaired/plantuml_150.svg) | 合并重复箭头属性，按原图可见的深色横线保留灰色描边。 | [11 条候选，新增 0 条](invalid-svg-repaired/plantuml_150.cpu-check.json) |
| [PlantUML 335](invalid-svg-repaired/plantuml_335.svg) | 在第 68 行补齐属性值引号。 | [5 条候选，新增 1 条](invalid-svg-repaired/plantuml_335.cpu-check.json)。新增路径的连接正确性尚待核查。[CPU 输出](invalid-svg-repaired/plantuml_335.old.svg) |

冻结的正式计数包含这 3 张首次推理或后处理失败。上表记录在同一冻结旧版上运行修复输入的补充结果。[冻结旧版逐图记录](primary-baseline/primary-60.csv)

## 打开全部输出

从仓库根目录运行以下命令，即可按逐图清单最后三列的相对路径打开输入 SVG、CPU 输出与运行记录。清单中的路径以本 README 所在目录为起点。

```sh
cd experiments/primary-results/primary-baseline
mkdir archive
tar -xzf primary-60.tar.gz -C archive
tar -xzf old-cpu.tar.gz
```

[首次推理归档](primary-baseline/primary-60.tar.gz) 保存逐样本的原始 token、完整解码文本、模型返回原文、状态及首次有效 SVG。[归档核验记录](primary-baseline/archive-verification.json) 给出传输包和样本文件的 SHA-256。[旧版 CPU 归档](primary-baseline/old-cpu.tar.gz) 保存输出 SVG、路径决策、几何证据和运行或失败记录。[CPU 执行清单](primary-baseline/baseline-execution.json) 绑定方法源码和各样本输出哈希，[执行脚本快照](primary-baseline/execution-source.tar.gz) 保留本次核验、运行、空间核查与备用集登记使用的源码。
