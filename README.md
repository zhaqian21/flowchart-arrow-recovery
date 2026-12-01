# flowchart-arrow-recovery
Research on recovering directed connections at arrow crossings in raster flowcharts.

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
