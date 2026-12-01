# 漏失虚线箭头恢复实验

恢复程序只接收原 PNG 和预测 SVG。DOT、待恢复边的标识及交点坐标仅用于构造对照和评分。算法和留出名单在提交 `566aec8` 冻结，随后运行留出评测。

## 三张开发图上的真实模型输出

复用 Unlimited-SVG 已生成的三份 SVG。只统计预先选中的六个交叉，同一张图中的目标有向边去重。完整交叉要求两条边的起终点和方向正确，且修复后的两条箭身几何相交。

| 样本 | 目标有向边（原预测 → 修复后） | 完整交叉（原预测 → 修复后） | 全图新增边复核 |
| --- | --- | --- | --- |
| 2 | 2/2 → 2/2 | 1/1 → 1/1 | 无新增 |
| 28 | 1/2 → 2/2 | 0/1 → 1/1 | 补回 Customer Support → Device Setup |
| 18 | 5/5 → 5/5 | 4/4 → 4/4 | 补回 Driver Allocation → Delay Alert，位于目标交叉之外 |
| 合计 | **8/9 → 9/9** | **5/6 → 6/6** | 2 条正确，0 条误补 |

两条新增边均经参考 DOT 和原预测逐条核对。三张图参与了开发和排错。这些数字度量选定交叉及新增边，不代表整图召回率。[开发图评分和输入哈希](pilot-results.json)

## 十二张留出图的配对实验

FlowGen 的 360 张 Graphviz 困难图中，按本仓库的规则筛出 76 张含交叉的图，其中 64 张包含交叉虚线。用有向图拓扑哈希排除三张开发图所属拓扑并去重后，剩 61 个候选拓扑；以固定种子排序，从中取 12 张，每图确定一条目标虚线及其交叉伙伴。清单保存布局哈希、目标和伙伴，评分前已提交。[固定清单](holdout.json) · [FlowGen 数据版本](https://huggingface.co/datasets/Anonymous112233/FlowGen/tree/61803d14034df2dc26e6c70b1f89606f33cc0e9c/test/graphviz/graph_hard)

三组实验使用相同的 12 张原始 PNG。从 Graphviz 布局生成三种输入 SVG，模拟已知错误。这样可以精确统计哪些边应被补回以及每一条误补。它覆盖同一渲染器下的删边与位置偏差，真实模型在新图上的召回率仍需独立测量。

| 输入 SVG | 正确恢复目标边 | 在参考位置恢复交叉 | 误补边数 |
| --- | ---: | ---: | ---: |
| 移除一整条交叉虚线及箭尖 | 4/12 | 4/12 | 0 |
| 原连线全部保留 | — | — | 0 |
| 原连线全部保留，每条连线和箭尖一起平移 2–5 个坐标单位 | — | — | 0 |

删边组的另外 8 张均未新增路径。方向按有序节点对核对；交点须与指定伙伴相交，距参考交点不超过 12 个单位（画布为 1024 × 1024）。两组对照各运行 12 次，共 24 次。[逐图结果](holdout-results.json)

## 复现留出评分

先安装仓库根目录的 `requirements-recovery.txt`，从上述固定版本取得 `graph_hard` 目录下的 DOT 文件。此次布局使用 Windows 版 Graphviz 12.2.1（20241206.2353）。在仓库根目录运行

```shell
python tools/screen_crossings.py path/to/graph_hard --out screening --review-svg
python tools/benchmark_recovery.py evaluate screening experiments/dashed-recovery/holdout.json --out local-results.json
```

评分器会逐图校验布局的 SHA-256。更换 Graphviz 或字体可能改变走线；使用其他布局做新实验时，用下列命令将其单独固定后再评分。

```shell
python tools/benchmark_recovery.py select screening new-manifest.json --count 12
```
