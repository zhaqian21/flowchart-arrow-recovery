# 端点搜索的独立配对评测

首批 60 张分配图中，新版实际接回 **0 条**。旧版的两条源端点错连都被新版保留，正确候选召回率和实际改接率均为 **0/2**。按协议启用的 60 张备用图中，可改接机会为 0。两批共 117 张产出了可配对的 SVG，每一对的新旧文件均逐字节相同。[配对统计](paired-summary.json) · [首批机会结果](primary-opportunity-outcomes.json) · [备用批机会冻结记录](reserve-opportunity-lock.json)

| 冻结指标 | 首批，主检验 | 备用批，单独评测 |
| --- | ---: | ---: |
| 分配图数 | 60 | 60 |
| 首次有效 SVG | 58 | 60 |
| 新旧 CPU 均完成 | 57 | 60 |
| 新旧 SVG 字节相同 | 57 | 60 |
| 旧版提出路线 / 无法定向 / 按重复拦截 | 56 / 47 / 5 | 51 / 44 / 2 |
| 旧版写入 / 新版写入 | 4 / 4 | 5 / 5 |
| 冻结的改接机会 | 2 | 0 |
| 搜索触发 / 实际新增正确改接 | 0 / 0 | 0 / 0 |
| 原有正确边损失 / 新增错连 / 新增重复线 | 0 / 0 / 0 | 0 / 0 / 0 |
| 端点待定 / 重复待定（两版各自） | 0 / 0 | 0 / 0 |
| 正确候选召回 / 最终实际改接 | 0/2、0/2 | 分母为 0 |
| 每图正确连接净增量，配对 95% 区间 | 0，［0，0］ | 0，［0，0］ |

主检验对全部 60 个文档组保留来源配额，固定种子进行 10,000 次配对重采样。首批有 0/60 张因新版受到损害，单侧 95% Clopper–Pearson 上界为 4.87%。配对增量的区间下界为零，未满足预设的收益门槛。达到 120 张的上限后停止扩样。首批 2 张无效 SVG 和 1 张后处理失败按全流程增量零计，3 份事后修复文件仅供此前的辅助检查。[冻结协议](../independent-validation/evaluation-protocol.md) · [首批逐图](primary-documents.csv) · [备用逐图](reserve-documents.csv)

## 两条错连为什么留在输出里

Graphviz 191 的 `N2→nest0_0` 在交点换了起点。PlantUML 283 的 `M1→N5` 穿过了原本应作为起点的汇合圆点。两例中，端点核验都把当前错误起点判为 `supported`，所以保留现有连线，搜索日志中的替代候选数为零。PlantUML 283 的真实圆点虽出现在 SVG 中，冻结节点解析器也没有给它分配节点 ID。[逐机会搜索记录](primary-opportunity-outcomes.json) · [原图与旧版核查](../primary-results/primary-baseline/edge-review.csv)

备用批旧版写入 5 条路径，逐条对照原图，5 条起点都对应正确的节点。另有两条候选在端点核验之前被去重拦截。PlantUML 117 的黑色虚线在原预测中已经存在。PlantUML 219 的红色虚线应从 Compiler Design 指向 User Experience Design，原预测中看不到这条箭身，去重仍把它拦下。它的候选起点是正确的，按冻结规则归入漏补，改接分母仍为零。[备用逐边判定及路径](reserve-old-review.json) · [219 原图与原预测局部](reserve-review-views/20fde053f2-dup-0.png) · [阶段计数](stage-counts.json)

| 来源 | 首批配对 / 分配 | 备用配对 / 分配 | 首批 / 备用的改接机会 |
| --- | ---: | ---: | ---: |
| Graphviz | 20/20 | 20/20 | 1 / 0 |
| Mermaid | 9/10 | 10/10 | 0 / 0 |
| PlantUML | 8/10 | 10/10 | 1 / 0 |
| FlowVQA | 20/20 | 20/20 | 0 / 0 |

首批包含 45 张虚线候选图和 15 张实线控制图，备用批分别为 40 和 20 张。来源和候选/控制组的绝对数、全流程与双版均完成的条件统计均单独列出。逐图耗时中位数为首批旧版 3.22 秒、新版 2.95 秒，备用批旧版 2.79 秒、新版 2.95 秒。[来源与角色分组](paired-summary.json) · [token 和逐图耗时](generation-and-cpu.csv)

## 完整交叉对

每个冻结交叉对都核对两条有向边的起点、终点、方向和交点前后的连续性。绝对数来自一次 AI 辅助核查，仍待独立复核。未确认的交叉保留在分母中。新旧结果相同另经文件哈希验证。坐标和显式 SVG 路径用于定位查看，评分没有从测试图拟合距离阈值。

| 批次与版本 | 原图交叉对 | 可确认完整 | 可见缺失或错接 | 未判定 | 无该版输出 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首批原始 SVG | 117 | 4 | 91 | 17 | 5 |
| 首批旧版 / 新版，各自 | 117 | 4 | 73 | 17 | 23 |
| 备用批原始 / 旧版 / 新版，各自 | 118 | 1 | 103 | 14 | 0 |

首批 Mermaid 168 的原始 SVG 可以渲染，冻结 CPU 解析器在孤立坐标处失败，因此该图的 18 对交叉在两版后处理均记无输出。备用原图的 6 个争议交点另行存档，未进入 118 个确定交叉的分母。逐对清单包含两条参考边、线型、原图坐标、输出哈希和判定理由。[首批逐对](primary-crossings.csv) · [备用逐对](reserve-crossings.csv) · [线型及可判定性分组](crossing-summary.json)

## 归档与复算

备用集先冻结 60 份原图标注，随后在同一台 4090 上按固定配置逐图生成一次。原始文本、解码文本、token、状态和首次 SVG 在服务器上逐图落盘。整批打包并拉回后，两端对全部样本分别核验文件哈希和 SVG 规范化结果。随后在服务器的独立 CPU 环境跑备用旧版，把机会清单提交到 GitHub，再从同一缓存打开新版搜索。首批新版复用原 Windows CPU 环境，备用旧版和新版均使用 Linux CPU。每批内的两次比较使用相同机器，7 个固定依赖版本一致。两批的最终统计在服务器计算。[推理前冻结提交](https://github.com/zhaqian21/flowchart-arrow-recovery/commit/93c987f) · [新版前机会冻结提交](https://github.com/zhaqian21/flowchart-arrow-recovery/commit/4f9c1f6368d4df6ae64f5f6bd6e0411e70adc90c) · [执行环境和校验](execution-locations.json)

从包含本目录的仓库根目录执行以下命令，可在装有 NumPy 的 Python 环境中直接从归档重新计算主统计、逐图表和逐机会结果。

```sh
python tools/score_paired_endpoint_search.py --published --out reproduced-paired-stats
```

- [备用首轮推理归档](reserve-60.tar.gz) 与 [首批首轮推理归档](../primary-results/primary-baseline/primary-60.tar.gz) 保存原始生成记录。备用包 SHA-256 为 `a9475326ffc15c330d0d364bfc8e669993057295636a7073afd955c237ec2723`。
- [备用旧版输出](reserve-old-cpu.tar.gz)、[首批新版输出](primary-search-cpu.tar.gz) 和 [备用新版输出](reserve-search-cpu.tar.gz) 保存 SVG 和诊断日志。[写入路径台账](written-path-ledger.json) 记录每条补线的完整路径、哈希、端点、箭尖和参考边。[匿名输出对照](anonymous-output-key.csv) 可供后续独立复核。
- [首批交叉对照图](primary-crossing-views.tar.gz)、[备用交叉对照图](reserve-crossing-views.tar.gz) 与 [评测脚本归档](evaluation-source.tar.gz) 提供复核材料。文件名含 `context` 的对照图上排为原图、下排为待核对图，五列依次显示第一条边的两端、第二条边的两端和交点。[文件校验值](artifact-sha256.json)
