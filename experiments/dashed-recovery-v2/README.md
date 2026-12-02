# 虚线片段续接与真实模型评估

本实验比较同一份 SVG 的三个版本：Unlimited-SVG 原输出、基线修复（v1）、增加虚线周期检查的修复（v2）。运行修复只需要原 PNG 和预测 SVG；参考连线用于构造开发数据、复核和评分。

## 真实模型输出

在用户部署的单张 RTX 4090 上，每张图生成一次，三个方法共用同一份预测。12 张图有 9 张产生可解析的 SVG。可评分的 20 条目标有向边中，10 条正确、4 条整条缺失、3 条接错节点、2 条方向反转、1 条只留下片段。两版修复在这 9 张图上均未追加箭头，各自补回 0/4，误补 0 条。所有有效预测的修复文件与输入预测逐字节相同。规则冻结后未用这批图调整参数。[逐图评分和判定依据](real-results.json)

| 子集 | 有效 SVG / 提交图数 | 目标有向边正确 | 完整交叉 | 整条漏边 |
| --- | ---: | ---: | ---: | ---: |
| 含交叉虚线 | 7/8 | 7/16 | 2/9 | 4 |
| 所选交叉只涉及实线 | 2/4 | 3/4 | 1/2 | 0 |
| 合计（三个方法结果相同） | **9/12** | **10/20** | **3/11** | **4** |

第 99 号标签不匹配，第 344 号属性重复，部署的 Studio 在 XML 解析阶段拒绝了两份输出，任务目录仅保留状态。第 72 号用满 30,000 token 后仍缺失闭合 SVG 标签。三张图各含一个交叉，共 6 条目标边，列为生成失败，未计入有效 SVG 的逐边分母。全批生成 82,516 个 token，任务耗时合计 1,558.3 秒。[生成记录与模型、输入、输出哈希](generation.json)

## 虚线追踪

v1 按笔画形状、两端切线和原图墨迹串联虚线。v2 在该轮匹配结束后，再检查剩余片段。两端须互为最佳续接，方向和横向偏移须相容，缺口中须多次出现与两端节距一致的墨迹和空隙。实线干扰或相邻平行线路可能提供连续墨迹，这两种情况有专门的回归测试。两版使用同一套端点匹配、箭尖判向和去重规则。

```shell
python tools/recover_arrows.py input.png prediction.svg --method v2 --trace-geometry --out repaired.svg --report trace.json
```

常规报告记录原始连通域数量、被各项条件滤除的数量、有效笔画和片段数量。开启几何诊断后还会记录每个保留笔画的中心、片段成员和片段结局。目标归因在修复结束后做：距离真值箭身 3 个 SVG 坐标单位以内的笔画算邻近，至少 3 笔邻近且占片段 80% 才视作目标片段。交叉附近的几何归属存在歧义。

## 独立开发集

从 FlowGen 筛选结果中排除了原三张开发图、原 12 张人工删边留出图和新 12 张真实输出留出图的拓扑，再按固定种子抽取 8 张。每张跑删去一条完整交叉虚线和保留全部连线两种条件，v1 与 v2 共用输入。

| 方法 | 删边后补回有向边 | 在参考位置恢复交叉 | 删边组误补 | 完整组误补 |
| --- | ---: | ---: | ---: | ---: |
| v1 | 3/8 | 3/8 | 0 | 0 |
| v2 | 3/8 | 3/8 | 0 | 0 |

第 20 号图在目标附近检出 9 笔，最长的目标片段只有 6 笔，被最短链长条件滤除。第 230 号检出 23 笔，两段过短，另一段的 9 笔被判定与已有 SVG 过于接近。新增续接通过了受控单测，在这 8 张图上没有增加边级召回。[开发清单](development-manifest.json) · [逐图记录](development-results.json)

规则在提交 `45e3654` 冻结。冻结后回看旧留出实验的 5 个零候选例，137、234、315、29 号在目标附近仅检出 2–4 笔，没有满足上述归因标准的片段。266 号检出 12 笔，其中一段串起 7 笔，低于 v1 的 8 笔门槛。这组回看只用于解释旧结果。[五图诊断](v1-zero-candidates.json)

## 复现

使用 Python 3.12、根目录的 `requirements-recovery.txt`、与 v1 相同的 FlowGen 版本和 Graphviz 筛选目录。开发集复现命令为

```shell
python tools/diagnose_recovery.py evaluate screening experiments/dashed-recovery-v2/development-manifest.json development-results.json
```

真实实验预先固定 8 张含交叉虚线的图和 4 张目标交叉仅涉及实线的图，共 14 个交叉对、26 条去重目标有向边。[真实样本清单](real-manifest.json)

```shell
python tools/archive_real_predictions.py --manifest experiments/dashed-recovery-v2/real-manifest.json --screening screening --archive real-audit --studio http://127.0.0.1:17860
python tools/evaluate_real_recovery.py prepare --manifest experiments/dashed-recovery-v2/real-manifest.json --screening screening --images real-audit/images --predictions real-audit/predictions --audit real-audit/review
```

归档器在不改变布局的情况下用每个 Graphviz 点 2 像素生成白底 PNG，通过本地转发的 Studio 提交。每图保存任务号、PNG/预测哈希、耗时与生成 token 数。恢复中断的批次时使用同一目录即可续查已提交任务。

按 `real-audit/review/protocol.txt` 先核对每条原预测的起终点和箭尖，再检查每条新增边。若定位仍有歧义，保留待定。完整交叉要求两条正确有向边的箭身在内部横穿。各图填写 `review.json` 后统一汇总

```shell
python tools/evaluate_real_recovery.py score --manifest experiments/dashed-recovery-v2/real-manifest.json --screening screening --images real-audit/images --predictions real-audit/predictions --jobs real-audit/jobs --audit real-audit/review --out real-results.json
```
