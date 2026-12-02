# 首批 60 张原始 PNG 的参考标注

标注于 Unlimited-SVG 生成前完成，提交 `60a96cc` 保存了当时的标注、收据和批次归档代码。[逐图收据](primary-receipt.json) 用 SHA-256 绑定原图和标注文件。首批含 45 张源码虚线候选、15 张实线对照，均使用发布者原图。下表按原图上可分辨的箭身横穿计数。

| 来源 | 图 | 节点 | 源图有向边 | 有可判定横穿的图 | 可判定横穿 | 其中涉及虚线 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Graphviz | 20 | 288 | 360 | 13 | 27 | 25 |
| Mermaid | 10 | 162 | 221 | 6 | 62 | 46 |
| PlantUML | 10 | 205 | 288 | 9 | 27 | 24 |
| FlowVQA | 20 | 406 | 452 | 1 | 1 | 0 |
| 合计 | 60 | 1,061 | 1,321 | 29 | 117 | 95 |

逐图文件记录了节点的几何身份、有向边、箭尖、虚实线和交叉边对。参考源码提供节点与边的标识，最终以发布 PNG 的可见笔画判定。此次为 AI 辅助目视标注；冻结协议中的两名评审将在恢复评分阶段独立核对输出。上述 117 处是原图中可评测的几何交叉，实际漏边和可改接机会需要对缓存预测另外标注。

- Graphviz 有 4 处共享起点附近的笔画无法分清，保留在逐图记录中，未计入表中横穿。
- PlantUML 的第 6 张发布图右侧截断。两个源节点位于画布外，涉及的五条有向边保留不可判定标记。
- FlowVQA 的唯一可见横穿出现在 `wiki00442`，原像素约 (654, 2577)。竖线由 O 连至 P，斜线由 Q 连至 R，均为实线。对同端点的平行边另存各自的箭尖坐标。

## 原始生成归档

批处理给每张原图分配固定任务目录，并在生成过程中写入实际输出 token ID。任务结束后保存完整解码文本、模型返回的规范化前原文、终止状态和哈希，有效输出另存 SVG。模型未返回文本的异常任务保存已经观察到的 token 前缀，并记录文本来源。重启执行器会核对既有归档并跳过已执行的任务。[归档预检](../independent-execution/archive-preflight.json)

以仓库根目录为当前目录，用以下命令从冻结缓存准备首批执行包。可将整个包传至受测实例，使用部署时的 Python 环境运行。启动后以日志与每个任务的 `status.json` 查看进度。结果按冻结锁哈希保存在工作台项目的 `outputs/independent-validation/` 下。

```shell
python tools/run_primary_batch.py stage --cache /path/to/frozen-inputs --receipt experiments/independent-annotations/primary-receipt.json --bundle /path/to/primary-dispatch
python /path/to/primary-dispatch/run_primary_batch.py run --studio-dir /path/to/verified-studio-adapter
```

此前一批 12 次生成保留了 9 份最终 SVG 与 1 份截断预览，未找到完整生成原文或真实 token 序列。已保留的历史产物及证据类型见[历史归档清单](../independent-execution/historical-archive-inventory.json)。
