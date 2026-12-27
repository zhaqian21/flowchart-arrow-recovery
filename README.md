# flowchart-arrow-recovery
Research on recovering directed connections at arrow crossings in raster flowcharts.

[全图有向边评分修复与 CPU 复算](experiments/full-graph-rescore.md)覆盖原始 SVG、补线消融、方向纠正及 BPMN 外部验证。118 张有效图的有向边 F1 从 77.09% 提高到 78.18%，交叉边对的改善集中在 3 张图上。

## 从原图补回 SVG 漏掉的虚线箭头

已有流程图 PNG 和同一张图的 Unlimited-SVG 输出时，可以在 CPU 上运行后处理。以下命令使用 Python 3.12。

```shell
python -m pip install -r requirements-recovery.txt
python tools/recover_arrows.py input.png prediction.svg --out repaired.svg --report arrows.json
```

脚本对齐两张图，从 PNG 中追踪预测 SVG 遗漏的虚线笔画，用原图箭尖确定方向，再与 SVG 中带文字的节点边界匹配。只有走向、两端归属和箭尖均有足够证据时才追加路径。报告记录新增箭头的起终点、虚线段数、箭尖位置和跳过的重复候选数。没有新增时，输出 SVG 与输入预测逐字节相同。

恢复方法针对**整条遗漏的虚线箭头**。第一版基线在固定的 12 张 Graphviz 留出图上补回了 4 条人为删除的交叉虚线，同组图的完整布局和连线偏移对照中各误补 0 条。三张已有模型输出的评分及复现步骤见[实验记录](experiments/dashed-recovery/README.md)。

使用 `--method v1` 复现上述基线。默认 `v2` 会对剩余片段额外检查一次，要求原图中可见的墨迹和空隙符合虚线周期。加 `--trace-geometry` 可将笔画中心、串联片段和过滤原因写入报告。两种方法在独立开发图和真实模型输出上的对比见[虚线续接实验](experiments/dashed-recovery-v2/README.md)。

超宽 PNG 可用 `--extraction native` 从原分辨率分块提取笔画，再映射回同一 SVG 坐标系。新盲测的人工删边恢复由 3/12 提高到 4/12；在三张已知真实预测上补回 3 条漏边，同时出现 1 条错连和 1 条重复补线。[原分辨率实验与逐图结果](experiments/native-resolution/README.md)

新增两个独立实验开关：`--node-check` 用原始 PNG 核验预测节点框，`--port-dedup` 按端部方向与节点归属去重。它们减少了控制图上的错连和重复；已知真实输出中，节点核验也丢失了 2 条正确补边，重复线仍未解决，故保持默认关闭。[四组消融与失败诊断](experiments/node-port-recovery/README.md)

后续的 `--stroke-dedup` 沿用原节点处理，把已有箭头和拟补箭头匹配到同一批原始笔画。三张已知真实输出的重复补线由 1 条降为 0，3 条正确补边全部保留，1 条错连仍存在。冲突证据不足的候选单独记录为待判定。该开关与 `--extraction native` 一起使用，默认关闭。[笔画归属去重的实验与使用方法](experiments/stroke-ownership/README.md)

`--endpoint-recheck` 在笔画去重后核验原图局部边界，并在有反证时释放局部框遮罩、追踪替代端点。新样式合成留出的正确补边从 6/12 提高到 9/12；三张已知真实输出中，3 条正确补边全部保留，剩余错连进入待判定，尚未自动改接。该开关默认关闭，并区分真正改接与仅抑制错误新增。[局部端点重判的证据与评测](experiments/local-endpoints/README.md)

额外开启 `--endpoint-search` 后，源框证据未知也会进入局部候选搜索。改接仍需新源端口、原箭身和原箭尖支持，并比较争议框处的实测穿越笔画与独立入边箭尖。该开关与 `--extraction native --stroke-dedup --endpoint-recheck` 一起使用，默认关闭。[待定端点搜索的 CPU 回归与实际改接统计](experiments/endpoint-search/README.md)

为检验端点搜索能否推广到新图，已从 3,833 张候选源图中冻结 60 张主测试图和 60 张备用图。首批已完成一次性推理，58 张首次 SVG 有效，57 张完成冻结旧版处理。逐边核查找到 2 条可改接机会，已按协议启用备用集。3 张事后修复版的 CPU 输出另行记录。[首批结果与逐图清单](experiments/primary-results/README.md) · [独立验证名单与冻结协议](experiments/independent-validation/README.md)

## 从 FlowGen 源码筛选交叉样本

运行环境为 Python 3.8 或更高版本和 Graphviz 的 `dot` 命令，筛选过程在 CPU 上完成。将 FlowGen 的 `.dot` 文件放在一个目录中，从仓库根目录运行：

```shell
python tools/screen_crossings.py path/to/graph_hard --out screening --review-svg
```

输入也可以是单个 `.dot` 文件。若 Graphviz 没有加入 PATH，可追加 `--dot "path/to/dot.exe"` 指定可执行文件。[FlowGen 数据目录](https://huggingface.co/datasets/Anonymous112233/FlowGen/tree/main/test/graphviz/graph_hard) · [Graphviz 下载](https://graphviz.org/download/)

脚本将 DOT 渲染成 SVG，提取箭身的贝塞尔曲线，近似为折线后计算相交位置。默认要求四个不同的有文字节点、交角至少 8°、交点距各箭身端点超过 4 个 Graphviz 坐标单位。交点周围由两条线交替穿出，沿同一方向重叠或仅相切的路径会被跳过。`--min-angle` 和 `--endpoint-margin` 可调整筛选阈值。这一口径会漏掉与无文字分流节点相连的箭头、共享端点后在别处相交的箭头，以及极小角度的交叉。

输出目录包含：

- `crossings.json` 记录每张图的候选交点、两条有向边的节点 ID 和文字、线型、角度，以及 Graphviz 版本。空列表表示该图没有通过当前规则的候选。
- `layout/` 保存命中样本的干净 SVG。`review/` 保存同一布局的编号交点图，编号与该图的 JSON 一致。两类 SVG 都由 `--review-svg` 开启。

交点坐标属于重渲染 SVG 的 graph 分组。发布版 PNG 可能使用不同字体或 Graphviz 版本；用它做评测时，应在原图中沿候选的两条边核实是否相交，另记原图像素坐标。如果选用本地重渲染版做实验，从 `layout/` 的干净 SVG 导出 PNG，向被测模型仅提供 PNG。

独立验证的首批与备用批各分配 60 张。117 张产出可配对的 SVG，新旧输出逐字节相同；冻结的两条源端点错连均未实际接回。[配对结果、归档与复算](experiments/paired-validation/README.md)

## Unlimited-SVG 矢量转换台

转换台用 Baidu Unlimited-SVG 把 PNG、JPEG、WebP 或 BMP 转成 SVG，提供生成预览、token 计数和 SVG 下载。推理使用单张支持 BF16 的 NVIDIA GPU。原图保留宽高比并填充到 2048 × 2048，固定使用贪心解码，最多生成 30,000 token。

按照 [Baidu 官方 Transformers 安装说明](https://github.com/baidu/Unlimited-SVG#transformers) 配好环境，并安装 `tornado`。在当前仓库根目录下载 [公开模型](https://huggingface.co/baidu/Unlimited-SVG) 并启动服务。

```shell
huggingface-cli download baidu/Unlimited-SVG --local-dir models/Unlimited-SVG
python studio/server.py
```

打开 [矢量转换台](http://127.0.0.1:17860) 后上传图片。需要「载入示例」时，可将一张 PNG 放到 `studio/example.png`。远程 GPU 可通过 SSH 将本地 17860 端口转发到服务器的 17860 端口。Windows 上也可用 `studio/forward.py`，它从标准输入读取单行 JSON，字段为 `hostname`、`port`、`username`、`password`、`host_key_sha256`（十六进制）、`local_port` 和 `remote_port`，需要安装 `paramiko`。

前端沿用 Baidu 的 SVG 实时预览脚本，来源和许可证见 [BAIDU-NOTICE.txt](studio/BAIDU-NOTICE.txt)。

模型输出含有同值的重复 XML 属性时，服务会移除多余属性并重新校验，将修复后的 SVG 写入该任务的结果。该任务的模型原文另存于服务器的 `outputs/web/<任务 ID>/raw-output.txt`。矢量校验测试可以用 `python -m unittest discover -s studio -v` 运行，无需下载模型。
