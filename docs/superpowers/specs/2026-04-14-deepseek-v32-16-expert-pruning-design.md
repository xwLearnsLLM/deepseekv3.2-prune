# DeepSeek-V3.2 16-Expert Pruning Design

## 背景

目标是在本地资源受限的条件下，为 `deepseek-ai/DeepSeek-V3.2` 产出一个可被 vLLM 离线推理加载的裁剪版本，优先满足以下要求：

- 第一阶段目标是 `2xH20` 可跑通。
- 基础能力要求降到“能正常对话、别明显坏掉”。
- 允许在工作区内提供本地 vLLM 兼容层，但不修改系统已安装的 vLLM。
- 原始模型目录 `/home/models/DeepSeek-V3.2` 视为只读输入。

本机已确认的模型和运行条件：

- 原始模型目录：`/home/models/DeepSeek-V3.2`
- 模型配置：`n_routed_experts=256`、`n_shared_experts=1`、`n_group=8`、`topk_group=4`、`num_experts_per_tok=8`
- 模型架构名：`DeepseekV32ForCausalLM`
- 现有运行环境：`vllm 0.17.0`

## 目标

本设计覆盖第一阶段的最小闭环：

1. 提供一个通用裁剪脚本，支持按 manifest 或默认策略裁剪 routed experts。
2. 默认导出一个 `16 experts / MoE layer` 的版本。
3. 重写配置和权重索引，使裁剪后模型结构自洽。
4. 保留一层工作区内的本地兼容入口，用于处理 vLLM 真实加载失败的情况。
5. 产出可复现的裁剪记录，支持后续扩展到 `32 experts` 或自定义专家集合。

## 非目标

第一阶段不做以下工作：

- 不追求恢复原始模型大部分能力。
- 不做自动化能力评测框架。
- 不修改原始模型目录中的任何文件。
- 不安装新 Python 环境。
- 不直接运行 vLLM；运行命令由用户手工执行。

## 总体方案

采用离线裁剪流水线：

`原始模型 -> 选择保留专家 -> 重写 checkpoint/config/index -> 产出 pruned 模型目录 -> 用户用 vLLM 验证`

默认版本不修改系统 vLLM，先尝试依赖现有 `vllm 0.17.0` 直接加载裁剪模型。只有在真实加载或生成失败时，才启用工作区中的本地兼容层。

## 默认裁剪策略

### 层范围

- `first_k_dense_replace=3`
- 因此前 3 层 (`layers.0` 到 `layers.2`) 视为 dense MLP，不参与专家裁剪。
- 从 `layers.3` 开始的 MoE 层参与 routed expert 裁剪。

### 专家分组语义

默认假设 `256` 个 routed experts 被均匀划分为 `8` 个连续组，每组 `32` 个专家：

- 第 0 组：`0..31`
- 第 1 组：`32..63`
- ...
- 第 7 组：`224..255`

该假设与 vLLM 当前 grouped-topk 路由实现一致：路由分组通过将专家维度 reshape 成 `(num_groups, experts_per_group)` 来完成。

### 默认保留规则

对每个 MoE 层：

1. 读取 `mlp.gate.weight`
2. 按上述分组将 256 个专家分成 8 组
3. 在每组内，根据该组每个专家对应的 gate 行向量强度排序
4. 每组保留前 2 个专家
5. 最终每层保留 `8 x 2 = 16` 个 routed experts

默认强度指标使用 gate 行向量的 L2 范数。该规则简单、可复现、无需额外数据集或在线统计。

### manifest 机制

默认策略只是 manifest 的自动生成方式之一。真正的重写逻辑只依赖 manifest。

manifest 表达为：

- 每层保留哪些原始 expert id
- 保留后的新编号映射到哪个原始 expert id

后续如果需要尝试 `32 experts`、人工指定关键专家、或更换打分策略，只需更换 manifest 生成逻辑，不必改 checkpoint 重写器。

## 输出目录与产物

裁剪后的模型输出在工作区内独立目录，建议位于：

- `deepseekv3.2-prune/artifacts/deepseek-v32-pruned-16e/`

目录内应包含：

- 新的 `config.json`
- 新的 `model.safetensors.index.json`
- 新的 safetensors shards
- 原样复制的 `tokenizer.json`
- 原样复制的 `tokenizer_config.json`
- 原样复制的 `generation_config.json`
- 原样复制的 `encoding/`
- 可选复制的 `configuration.json`
- `prune_manifest.json`
- `prune_report.md`

原始模型目录保持不变。

## 组件设计

### 1. 主入口脚本

建议入口：

- `scripts/prune_deepseek_v32.py`

职责：

- 解析命令行参数
- 校验输入输出目录
- 决定使用默认策略还是外部 manifest
- 调用专家选择模块
- 调用 checkpoint 重写模块
- 调用产物校验和报告生成模块

### 2. 专家选择模块

建议位置：

- `deepseekv32_prune/selection.py`

职责：

- 读取必要的 gate 相关权重
- 根据默认规则生成每层保留专家集合
- 支持从外部 manifest 文件读取保留结果
- 输出统一 manifest 数据结构

### 3. checkpoint 重写模块

建议位置：

- `deepseekv32_prune/rewrite.py`

职责：

- 流式读取原始 safetensors shards
- 保留非 MoE 权重
- 保留 shared experts 权重
- 删除未保留 routed experts 的权重
- 将保留 routed experts 重新编号为连续的 `0..15`
- 切片重写 router 相关张量
- 生成新的 shard 文件与新的索引文件
- 复制 tokenizer 与编码相关文件

### 4. manifest 与报告模块

建议位置：

- `deepseekv32_prune/report.py`

职责：

- 写出 `prune_manifest.json`
- 写出 `prune_report.md`
- 记录输入路径、输出路径、裁剪配置、每层保留结果和一致性检查结果

### 5. 本地兼容层

建议位置：

- `deepseekv32_prune/vllm_compat/`

职责：

- 仅在现有 vLLM 无法加载或生成时启用
- 通过工作区内入口脚本或 `PYTHONPATH` 覆盖，不改系统安装
- 第一阶段不预设复杂改动，仅保留扩展位置

## checkpoint 重写细节

### 保留不变的内容

以下内容直接复制，不做结构修改：

- embedding 权重
- attention 权重
- dense MLP 层 (`layers.0..2`)
- `mlp.shared_experts.*`
- normalization、lm head、DSA/indexer 相关权重
- tokenizer 与 encoding 文件

### 需要重写的内容

对于每个 MoE 层，需要重写：

1. `mlp.experts.<expert_id>.*`
2. `mlp.gate.weight`
3. `mlp.gate.e_score_correction_bias`

重写规则：

- 仅保留 manifest 中的 routed experts
- 按 manifest 中定义的顺序重新编号为 `0..15`
- `mlp.gate.weight` 只保留对应的 16 行
- `mlp.gate.e_score_correction_bias` 只保留对应的 16 个元素

### 配置更新

`config.json` 至少更新以下字段：

- `n_routed_experts: 256 -> 16`

第一阶段默认保持以下字段不变：

- `n_group = 8`
- `topk_group = 4`
- `num_experts_per_tok = 8`
- `n_shared_experts = 1`
- 其他 attention、DSA、rope、dtype、量化相关字段

保留 `8/4/8` 路由结构的原因是：

- 这样最接近原始 grouped-topk 逻辑
- 裁剪后每组还保留 2 个专家，`topk_group=4`、`num_experts_per_tok=8` 仍然成立
- 等价于从被选中的 4 个组中，各取 2 个专家参与最终路由

## 数据流设计

默认执行流程如下：

1. 读取原始 `config.json`
2. 静态校验模型是 `DeepSeek-V3.2`，且存在 MoE 所需字段
3. 从 gate 权重生成或读取 manifest
4. 对 manifest 做结构校验
5. 流式遍历原始 shards，生成新的权重 shards
6. 生成新的 `model.safetensors.index.json`
7. 重写 `config.json`
8. 复制 tokenizer、encoding、generation config 等辅助文件
9. 生成 `prune_manifest.json`
10. 生成 `prune_report.md`
11. 对输出目录做静态一致性检查

## 静态校验规则

裁剪脚本必须在产出完成前做以下校验：

- `n_routed_experts % n_group == 0`
- `topk_group <= n_group`
- `num_experts_per_tok <= n_routed_experts`
- `num_experts_per_tok <= topk_group * (n_routed_experts / n_group)`
- 每个 MoE 层保留专家数一致
- manifest 中专家 id 合法且无重复
- `mlp.gate.weight` 与 `mlp.gate.e_score_correction_bias` 的切片长度与保留专家数一致
- 新索引文件中不存在悬空权重引用
- 输出目录中的 config 与实际权重结构一致

任一校验失败时，脚本必须退出并明确报错，不输出伪成功结果。

## vLLM 兼容策略

### 默认路径

先假设现有 `vllm 0.17.0` 可以直接加载裁剪模型。

目前已确认：

- `DeepseekV32ForCausalLM` 已在现有 vLLM 中注册
- vLLM 执行端使用 `deepseek_v2.py`
- `n_routed_experts`、`n_group`、`topk_group`、`num_experts_per_tok` 都从模型 config 读取

因此第一阶段优先尝试“只改模型，不改 vLLM”。

### 兼容层触发条件

只有出现以下情况时，才启用本地兼容层：

1. 加载期失败  
   例如 config 校验、权重 shape、权重名映射失败

2. 路由期失败  
   例如 grouped-topk 或相关 kernel 对裁剪后专家数不接受

3. 生成期失败  
   例如启动成功但出现 NaN、空输出、明显异常重复或乱码

### 兼容层边界

兼容层仅允许放在工作区内，通过本地入口脚本或 `PYTHONPATH` 启用。第一阶段不主动复制整份 vLLM 代码，只在确认失败点后做最小补丁。

## 验收标准

### 静态验收

由裁剪脚本完成：

- 成功生成完整输出目录
- 成功通过全部结构一致性检查
- 成功生成 `prune_manifest.json`
- 成功生成 `prune_report.md`

### 运行验收

由用户使用 vLLM 手工执行：

1. 模型可以在 `2xH20` 上完成加载
2. 对 2 到 3 个短 prompt 能生成可读回答
3. 输出不是空串，不是持续重复，不是明显乱码
4. 运行日志中没有 shape error、kernel error、NaN error

### 失败后的处理优先级

如果失败，优先按以下顺序定位：

1. 先区分是结构/兼容失败，还是能力退化
2. 如果是结构/兼容失败，补本地兼容层
3. 如果是能力退化但结构正确，优先尝试新的 manifest 或 `32-expert` 版本

## 风险与取舍

### 主要风险

1. 默认的 gate 范数启发式不一定保留真正重要的专家
2. 16 experts 版本即使可加载，能力也可能退化明显
3. 现有 vLLM 对 DeepSeek-V3.2 的 DSA/FP8/路由路径存在环境相关行为差异

### 当前取舍

- 优先实现“最小闭环可复现”
- 先做通用脚本，再默认导出 16-expert
- 不提前过度设计兼容层
- 保持 manifest 机制，给后续能力修复留空间

## 后续实现范围

本 spec 对应的下一步实现应包含：

1. 脚本与模块骨架
2. 默认 16-expert manifest 生成
3. checkpoint/config/index 重写
4. 输出目录静态校验
5. 产出报告
6. 预留但不强行实现 vLLM 本地兼容入口
