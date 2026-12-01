# 按原图笔画归属去重

本轮单独改去重，沿用原节点处理。新增 `--stroke-dedup`，把已有 SVG 箭头与拟补箭头匹配到同一批原始 PNG 笔画，比较它们是否属于同一条箭身。新开关默认关闭。

```shell
python tools/recover_arrows.py input.png prediction.svg --extraction native --stroke-dedup --trace-geometry --out repaired.svg --report repaired.json
```

该开关要求原分辨率提取，并与 `--node-check`、旧 `--port-dedup` 分开使用。两组实验的节点候选、遮罩、候选生成及箭尖判断相同，均在 CPU 上运行。

## 判定过程

从原图笔画的双向相邻匹配得到观察到的短链，至少包含四笔。每笔保留稳定 ID。新候选只能使用生成它的笔画，匹配距离按线宽限制；已有 SVG 路径允许更大的布局偏移。匹配需要路径方向一致及足够长度覆盖，短链的端部不能无限延伸来解释长路径。

先确定两条路径是否在同一有向节点对之间、且几何位置接近，再作以下判定：

- **重复**：两条路径明确归属同一条原图笔画链，阻止新增。
- **平行**：分别归属不同笔画链，存在重叠的纵向范围及独立的横向间距，保留新增。
- **待判定**：存在几何冲突但笔画证据不足或归属有歧义，暂不新增，单独计数。
- **无相关冲突**：沿用原方法的其余去重规则。

报告 `stroke_decisions` 记录笔画 ID、距离、覆盖率和判定。待判定项另存 `candidate_points_svg`，可以直接定位复核；`stages.deferred_duplicates` 单独记录其数量。开启 `--trace-geometry` 后，笔画中心与候选的生成 ID 也写入报告。

## 冻结与划分

名单在 `72a3425` 固定，方法在 `8d8afee` 冻结。排除全部此前使用的拓扑后仅剩 9 个合格拓扑，全部纳入，保留原排除规则。方法冻结后未按留出或真实诊断结果改参数。[协议](protocol.md) · [留出名单](holdout.json)

所有已有真实输出都参与过早期评测，本轮第 89、193、337 号只作已知案例诊断；本轮没有新的真实输出盲测，也未重新运行模型推理。

此次新留出隔离的是拓扑，渲染仍来自同一 Graphviz 管线。跨渲染样式和未见真实模型输出的泛化尚未验证。

## 结果

| 数据与指标 | 原方法 | 笔画归属 |
| --- | ---: | ---: |
| 8 张开发图：正确补边 | 5/8 | 5/8 |
| 9 张新留出：正确补边 | 2/9 | 2/9 |
| 新留出：候选抵达两端 | 3/9 | 3/9 |
| 开发及新留出：错连 / 重复 / 待判定 | 0 / 0 / 0 | 0 / 0 / 0 |
| 32 个控制条件：正确补边 | 15/16 | 15/16 |
| 控制图：重复补线 | 9 | 0 |
| 控制图：真实平行线恢复 | 11/12 | 11/12 |
| 控制图：错连 / 待判定 | 0 / 0 | 0 / 0 |

各组未观察到原有正确补边损失。控制图中一个较粗线宽的平行箭头，两组均未补回，仍计为漏补。新留出的成功样本为第 10、221 号；其余目标边均未补回。这批原方法没有重复新增，不能单独证明去重泛化，只表明未观察到召回退化。[开发逐图结果](development-results.json) · [新留出逐图结果](holdout-results.json)

三张已知真实输出的逐条复核如下。新方法保留的所有路径与既有人工判定中的路径数据完全相同，输入哈希也相同，因此沿用此前的空间复核结论。

| 方法 | 正确补边 | 错连 | 重复补线 | 待判定 | 原有正确补边损失 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原方法 | 3 | 1 | 1 | 0 | 0 |
| 笔画归属 | 3 | 1 | 0 | 0 | 0 |

第 193 号的重复候选与已有箭头均匹配到同一组 10 个原图笔画。新候选的匹配覆盖率约 74.6%，已有路径约 96.6%，因共享同一条观测箭身而判为重复。第 89、193、337 号原本正确的三条补边全部保留。伪节点框造成的那条错连仍存在；节点核验留待独立实验。[逐条真实诊断](real-diagnostic.json)

32 个控制条件分别改变线宽、端口间隙、横向偏移、颜色，并包含预先指定的参数交互、反向箭头、缺边、文字噪声和完整布局。每种重复副本条件都与真实平行箭头条件成对。正确补边与平行线保留率和误补一起计分，待判定不计为成功恢复。[控制图逐项结果](control-results.json)

新增几何反例覆盖短链不能解释长箭身、被节点遮住但相距很远的已有路径、候选不能借用邻近箭身的笔画。歧义候选另有端到端测试。自身证据仅由短碎片组成的候选可能仍会进入待判定，受遮挡的平行线恢复是后续需要验证的局限。

## 复现

使用 `requirements-recovery.txt` 和原有筛选目录。`archive` 下应有 `images/` 与 `predictions/`，源文件只用于评测。

```shell
python tools/benchmark_ownership.py evaluate screening experiments/dashed-recovery-v2/development-manifest.json --out development-results.json
python tools/benchmark_ownership.py evaluate screening experiments/stroke-ownership/holdout.json --out holdout-results.json
python tools/benchmark_ownership_controls.py --out control-results.json
python tools/benchmark_ownership.py outputs archive --sources graphviz_193 graphviz_89 graphviz_337 --out real-variants
```

布局与输入、预测、方法源码均记录 SHA-256。Graphviz 评测包含人工删除一条交叉虚线和完整布局两个条件，正确补边按起点、终点及方向评价。真正同节点对的平行线由控制图单独计分。真实输出的新增路径需要依据原图空间位置和方向判定，不能仅凭模型识别的节点文字。
