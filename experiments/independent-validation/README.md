# 独立验证数据与评测冻结

本轮完成历史曝光排除、新数据盘点和 **60 张主测试图 + 60 张备用图** 的身份冻结。恢复方法固定在 `9d1d0736ce85484bbad4402220d65061319f2cba`，尚未对这些图生成 Unlimited-SVG 输出或运行恢复评分。这里记录的是实验准备结果，方法是否在新数据上有效需由后续盲评回答。

## 历史曝光排除

[`exposure-manifest.json`](exposure-manifest.json) 从历史提交 `ae4fc043b45490da6c31eb57c9e9f2f4454a87a2` 的实验记录、生成记录和控制生成器建立排除清单，保留每条来源的 Git 文件校验值及记录位置。

- 68 个已使用的 FlowGen 原图及其拓扑组，包含开发、旧留出、诊断和生成失败样本。
- 76 个合成条件，归并为另外 5 个拓扑组；合计排除 73 个拓扑组。
- 已归档的 15 张旧原图和 1 张手工测试图，记录精确哈希及旋转感知指纹。
- 旧生成批次的 9 个成功来源和 3 个失败来源均保留曝光身份；手工单元测试及其派生图继续属于开发数据。

排除规则同时检查来源编号/文档、去标签的有向拓扑、源码内容、原图字节和感知近似。FlowGen 同一测试编号跨渲染器和难度保守地视为可能同源；FlowVQA 同一原文章和同图多问答合并为来源组。主测试、备用和不同渲染器共享排除集合。

## 新数据盘点

共解析 **3,833 张原图对应的源图**，均有固定版本中的原始 PNG 身份。源码盘点不读取模型输出，也不按恢复成功率筛图。

| 来源与范围 | 盘点图数 | 历史来源/拓扑排除后 | 源码含虚线 |
| --- | ---: | ---: | ---: |
| FlowGen Graphviz test，easy + medium | 720 | 584 | 720 |
| FlowGen Mermaid test，easy + medium + hard | 1,080 | 876 | 1,080 |
| FlowGen PlantUML test，easy + medium + hard | 1,080 | 876 | 1,080 |
| FlowVQA 原始 test 图 | 953 | 953 | 5 |

“历史排除后”是原图下载和跨批次去重之前的数量，不是最终名单。FlowVQA 的 9,475 条问答仅对应 953 张图，不能当作 9,475 个独立样本。

来源固定为 [FlowGen `61803d1`](https://huggingface.co/datasets/Anonymous112233/FlowGen/tree/61803d14034df2dc26e6c70b1f89606f33cc0e9c) 与 [FlowVQA `528cb59`](https://github.com/flowvqa/flowvqa/tree/528cb599fd76736ee065da5b7104d70de8726865)。逐图源码、拓扑、发布者原 PNG 标识与解析状态见 [`flowgen-inventory.json`](flowgen-inventory.json) 和 [`flowvqa-inventory.json`](flowvqa-inventory.json)。原始图片保存在外部缓存，本仓库保存其来源和校验值；数据使用遵循对应发布者的授权。

Graphviz 720 张源码由 Graphviz 12.2.1 重渲染并检查拓扑一致性，其中 17 张出现虚线相关交叉；历史排除后剩 **12 张**，均进入主测试集。这只是重渲染布局中的交叉。Mermaid、PlantUML 和 FlowVQA 的原图交叉数尚未标注，不能把 120 张名单称为 120 张已确认的交叉图。

## 冻结名单

| 来源 | 主测试 | 备用 | 主测试中含虚线源码 / 实线对照 | 备用中含虚线源码 / 实线对照 |
| --- | ---: | ---: | ---: | ---: |
| Graphviz | 20 | 20 | 20 / 0 | 20 / 0 |
| Mermaid | 10 | 10 | 10 / 0 | 10 / 0 |
| PlantUML | 10 | 10 | 10 / 0 | 10 / 0 |
| FlowVQA | 20 | 20 | 5 / 15 | 0 / 20 |
| 合计 | **60** | **60** | **45 / 15** | **40 / 20** |

配额全部填满，共 120 个不同的来源/拓扑组。外部 FlowVQA 只有 5 张含虚线源码，另外 35 张明确作为实线对照，不能充作虚线恢复机会。是否有可改接的真实漏边还取决于原图标注和后续模型输出。

[`sampling-plan.json`](sampling-plan.json) 的种子、配额、来源处理顺序和排序规则在提交 `ccf4232` 中提前声明；曝光清单、完整盘点和抽样脚本在提交 `fa6d659` 中保存，随后才选择名单。抽样优先源码重渲染虚线交叉，其次含虚线源码，再是实线对照；同层按固定 SHA-256 顺序取图。它是偏重目标结构的独立输入集，不用于估计自然数据中的交叉发生率。

[`test-manifest.json`](test-manifest.json) 保存每张原图的固定版本 URL、源图拓扑、批次、图像 SHA-256 和四方向感知指纹。[`selection-audit.json`](selection-audit.json) 保存全部 169 次候选决策：接受 120 张、拒绝 49 张；拒绝原因可能同时命中来源和拓扑规则。网络或身份校验失败会中止，不会自动换图。

## 冻结评分规则

完整规则见 [`evaluation-protocol.md`](evaluation-protocol.md)，生成配置见 [`generation-config.json`](generation-config.json)。关键约束为：

1. 同一原 PNG 只生成一次，共享同一缓存 SVG，比较原始输出、旧端点核验和新端点搜索。失败及不可判定图保留在完整流程报告中。
2. 原图真值在查看新版恢复结果前建立。评测源码和答案不进入恢复算法；新增路径由两名评审隐藏版本身份后独立核对。
3. 正确恢复必须实际写入 SVG，且源节点、目标节点、方向和整条路径均正确。分别报告真正正确改接、原正确边损失、新增错连和重复补线。
4. 主测试始终为首批 60 张。仅当旧版标注得到的可改接机会少于 20 条时，在查看新版结果前启用整批备用；备用单报，合并只作补充描述。
5. 主效果为每图正确连接增量，固定分层配对 bootstrap 10,000 次。探索性有效要求增量 95% 区间下界大于零，同时损害图率单侧 95% 上界小于 5%。子组不替代主检验。
6. 查看结果后改变方法、阈值、提示词或筛选规则，则该批次转为开发数据，修改版本使用新的独立批次。

## 复现与完整性核验

需要 Python 3.12 和仓库固定依赖。以下命令以仓库根目录为当前目录，`/path/to/cache` 替换为外部缓存目录。

```shell
python -m pip install -r requirements-recovery.txt
python tools/freeze_independent_validation.py --plan experiments/independent-validation/sampling-plan.json --exposure experiments/independent-validation/exposure-manifest.json --inventory experiments/independent-validation/flowgen-inventory.json experiments/independent-validation/flowvqa-inventory.json --cache /path/to/cache --out experiments/independent-validation
python tools/verify_independent_validation.py --cache /path/to/cache
```

第一条数据命令按已冻结规则获取发布者原 PNG 并复现名单；已有名单仅允许相同内容。第二条验证命令完全离线，重新执行完整抽样过程，检查所有接受和拒绝记录、120 张原图字节、来源/拓扑/近似图隔离、配额和恢复源码。被抽样检查过但未入选的图片也需保留在缓存，缺失时离线核验失败。

[`freeze-lock.json`](freeze-lock.json) 绑定名单、协议、配置、盘点和准备脚本的校验值；仓库文本统一按 LF 计算，PNG 按原始字节计算。[`verification-report.json`](verification-report.json) 保存本次离线核验及运行环境。创建锁只在首次准备完成时使用 `--create-lock`；后续核验直接使用现有锁。准备工具的 25 项单元检查覆盖源语法拒绝、同源排除、近似图去重、不可变输出和伪造抽样记录检测，没有运行新图的恢复方法。

## 下一阶段

先完成原 PNG 的连接与交叉标注。生成前还需补齐批处理归档：当前工作台仅在修复重复 XML 属性时保存原始文本，后续执行器必须为每个成功、截断和无效任务记录原始 token/文本及终止状态，并先用旧开发输入验证、记录归档层哈希。然后才对冻结名单生成一次缓存输出，按协议决定是否启用备用并进行盲评。本轮没有启动 GPU 推理。
