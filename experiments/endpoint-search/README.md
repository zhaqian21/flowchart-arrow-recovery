# 待定边实际改接：CPU 回归结果

本轮在 PR #7 的端点核验上增加 `--endpoint-search`。源框证据为未知时也搜索替代起点；只有原图支持完整穿越、正确源端口和原箭尖，且没有成立的中间节点终止解释时，才输出改接。

相对 PR #7，已有数据中 **4 条待定边真正接回正确节点：3 条合成样本、1 条真实模型输出**。原有正确补边损失、新错连和重复补线均为 0。所有评测在 CPU 上使用已有图片与 SVG，没有新模型推理。

## 配对结果

| 已有图集 | PR #7 正确补边 | 本轮正确补边 | 本轮新增正确改接 | 旧正确损失 | 错连 / 重复 | 端点待定变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 个原开发合成条件 | 12/12 | 12/12 | 0 | 0 | 0 / 0 | 4 → 4 |
| 16 个原样式留出条件，现为回归 | 9/12 | 12/12 | 3 | 0 | 0 / 0 | 7 → 4 |
| 三张真实模型输出：193、89、337 | 3 | 4 | 1 | 0 | 0 / 0 | 1 → 0 |
| 旧 8 张 Graphviz 删边 / 完整预测回归 | 5/8 | 5/8 | 0 | 0 | 0 / 0 | 0 → 0 |

原样式组的 annotation、crossing、duplicate_labels 各新增 1 条正确改接。三条旧可恢复待定边的正确端点候选召回为 **3/3**，全部实际写入 SVG；原箭身覆盖为 100%，箭尖位移为 0。合成条件中剩余 8 条待定来自缺少上游连续箭身或平行干扰，真值中均没有应补的该条连接。旧 8 图仍有 3 条漏边，未计入恢复成功。

[原开发结果](development-results.json) · [原样式组结果](style-regression-results.json) · [真实输出结果](real-results.json) · [旧图回归](regression-results.json)

## 第 193 号的实际改接

原图连接是 **Wallet Management → Consensus Mechanism Development**。预测 SVG 将边注释 “manages real estate” 误当作独立节点，先前补线从这个伪节点出发；PR #7 将其设为待定。

本轮输出从真实椭圆起点出发，沿原有紫色虚线到达同一箭尖。预测节点身份由 `node-2 → node-25` 改为 `node-8 → node-25`。预测文字分别是 Web Materials 和 OpenShift Builds Export；评分依据原图空间位置及参考 `edge5`，而非预测文字。

![第193号原图局部](graphviz_193-original-crop.png)

![实际输出路径叠加于原图](graphviz_193-reconnection-crop.png)

叠加图中，绿色圆圈是接回的源节点端口，红色圆圈是原先错误起点，蓝色圆圈是保持不变的箭尖；粉色细线表示本次实际输出路径。图片只用于输出后的空间复核，未参与方法输入。

新路径完整保留旧箭身及箭尖；争议框前、框内、框后分别有 4 个实测虚线笔画支持，源端口外推 1.58 分析像素，实测虚线周期 3.51 像素。独立入边箭尖最高匹配分数为 0.514，低于沿用的 0.72 门槛。实际输出路径 SHA-256 与评分决策逐条匹配。[空间判定与原图哈希](real-adjudication.json)

## 方法与验收

1. 未知源框也进入有界、非破坏性的局部搜索；原节点、文字遮罩和输入 SVG 保持可用于原解释。
2. 替代路径必须保留原箭身和箭尖，接到有原图支持的源节点端口，且不能跨越过长的空白。
3. 在争议框入口检查独立入边箭尖，同时要求框前、框内、框后的实测笔画连续。存在入边箭尖时保留中间节点终止解释；仅有更长候选路径不构成穿越证据。
4. 预测文字遮罩保持不变。对于被遮住的箭尖窗口，计算所有遮挡像素取值中最大的模板相关分数；只有所有候选箭尖模板都无法成立，才判定无入边箭尖。裁剪不完整、遮挡仍容许箭尖或存在多个有效源节点时继续待定。
5. 改接后继续执行笔画归属去重。评分同时核对 `action=reattach`、`final_outcome=added`、端点 ID 和输出路径哈希。重复参考边、仅选中候选及仅抑制错误都不算实际恢复。

68 项不同测试通过，覆盖真实中间节点入边箭尖、遮挡与部分可见证据、图像边界、竞争端点、推测空白与实测笔画区分、去重后记账，以及遮挡相关性上界的独立穷举校验。

## 冻结与过拟合约束

协议在 `35cad7e` 固定，方法和评分脚本在 `9d1d073` 冻结。冻结前使用已曝光的 4 条待定边诊断候选搜索是否能找到起点；冻结后完整运行固定名单，未依据结果修改方法或阈值。每份结果保留输入、基线、方法与评分脚本哈希。

方法仅接收 PNG 和预测 SVG；样本编号、节点文本、参考源文件与真值不参与改接。对照包含真实共线中间节点、浅色和断裂边框、缺少连续上游笔画、平行与交叉干扰、重复节点文字。

这些数据全部已曝光，因此结果是已有失败的修复与回归证据，**不能作为独立数据泛化结论**。当前处理虚线箭头的源端点恢复；新源节点还需要存在于预测 SVG 中。独立来源的验证应另行固定样本与参数。

## 使用与复现

```shell
python tools/recover_arrows.py input.png prediction.svg --extraction native --stroke-dedup --endpoint-recheck --endpoint-search --out repaired.svg --report arrows.json
```

新开关默认关闭；省略它保持 PR #7 的行为。依赖见仓库的 `requirements-recovery.txt`，全部可在 CPU 上运行。

```shell
python tools/benchmark_endpoint_search.py synthetic experiments/local-endpoints/development.json --baseline experiments/local-endpoints/development-results.json --out development-results.json
python tools/benchmark_endpoint_search.py synthetic experiments/local-endpoints/holdout.json --baseline experiments/local-endpoints/holdout-results.json --out style-regression-results.json
python tools/benchmark_endpoint_search.py regression /path/to/screening experiments/dashed-recovery-v2/development-manifest.json --baseline experiments/local-endpoints/regression-results.json --out regression-results.json
python tools/benchmark_endpoint_search.py real /path/to/real-output-audit-v1 --baseline experiments/local-endpoints/real-diagnostic.json --out /path/to/endpoint-search
```

真实新路径先标为待人工评分。完成空间复核后，使用下列命令对已保存报告重新汇总，不再运行恢复：

```shell
python tools/benchmark_endpoint_search.py real /path/to/real-output-audit-v1 --baseline experiments/local-endpoints/real-diagnostic.json --out /path/to/endpoint-search --adjudication experiments/endpoint-search/real-adjudication.json --score-only
```
