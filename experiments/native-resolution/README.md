# 原分辨率虚线笔画提取实验

超宽流程图缩放后，虚线间隙可能小到一个像素，笔画的形状与间隔难以识别。本实验比较两种笔画提取方式。默认 `resized` 在对齐后的图像中提取；`native` 在原始 PNG 的重叠分块中提取，然后映射到相同坐标系。两组共用 v2 的片段串联、节点边界、箭尖检测和去重代码，后续图像证据也来自同一幅对齐图。

```shell
python tools/recover_arrows.py input.png prediction.svg --method v2 --extraction native --out native.svg --report native.json --trace-geometry
python tools/recover_arrows.py input.png prediction.svg --method v2 --extraction resized --out resized.svg --report resized.json --trace-geometry
```

分块核心默认 1024 像素，`--tile-size` 可调整。重叠范围包含允许的最长笔画及对比度滤波邻域，跨裁剪边界的连通域会被跳过。每条完整笔画归其中心所在的核心块所有。检测坐标按缩放比例、整数留白和像素中心偏移映射，长度、方向及宽度也随之变换。报告中的 `components` 是所有重叠块的连通域观测总数，`extracted_dashes` 是归属去重后的笔画数，`native_overlap_dashes_discarded` 记录重叠区排除量。

## 数据与指标

开发集沿用 v2 的 8 张独立开发图。新盲测集有 12 张图，其拓扑排除了原三张开发图、原人工删边留出图、真实模型输出评测图和 v2 开发图，名单在代码开发前已固定。[开发图清单](../dashed-recovery-v2/development-manifest.json) · [盲测名单](holdout.json)

每张图从同一 Graphviz 布局以每点 2 像素生成原始 PNG，并生成 1024 × 1024 坐标系的输入 SVG。两种提取方式使用逐字节相同的 PNG 和预测。实验包括删除一条交叉虚线及其箭尖，以及保留所有连线两个条件。这里的 SVG 来自可控的 Graphviz 布局。

- **抵达两端**要求一条保留候选在现有节点匹配规则下到达两个正确节点，方向暂不计，且至少 80% 的等间隔箭身采样点距目标箭身不超过 3 个 SVG 单位。
- **正确补边**要求实际输出新增了正确起点、终点与方向的路径。
- **正确交叉**另要求该路径与指定伙伴相交，交点距参考位置不超过 12 个单位。
- **误补**统计删边条件下其余所有新增路径，以及完整条件下所有新增路径。

## 复现

使用仓库的 `requirements-recovery.txt` 和已有的 FlowGen 筛选目录。布局 SHA-256 必须与名单一致。

```shell
python tools/benchmark_native.py evaluate screening experiments/dashed-recovery-v2/development-manifest.json --out development-results.json
python tools/benchmark_native.py evaluate screening experiments/native-resolution/holdout.json --out holdout-results.json
```

选择新的图集时使用独立输出路径。默认种子固定，排除文件可传入列表格式或含 `samples` 的已有名单。

```shell
python tools/benchmark_native.py select screening new-manifest.json --count 12 --exclude experiments/dashed-recovery/holdout.json experiments/dashed-recovery-v2/development-manifest.json experiments/dashed-recovery-v2/real-manifest.json
```
