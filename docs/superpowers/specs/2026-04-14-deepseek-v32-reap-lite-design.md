# DeepSeek-V3.2 REAP-lite Pruning Design

## 背景

当前工作区中已经存在一套 DeepSeek-V3.2 裁剪工具链，其默认专家选择策略位于 `deepseekv32_prune/selection.py`，核心方法是基于 `mlp.gate.weight` 的专家行向量范数进行分组内排序与保留。

该默认策略满足了“低工程复杂度、无需推理”的目标，但它只利用了 router 偏好信息，没有利用 routed expert 自身权重强度。与 REAP 一类方法相比，这个信号偏弱。

本次目标是在不修改现有默认脚本行为的前提下，新增一套 REAP-lite 路径：

- 不依赖 activation-aware calibration
- 不依赖完整 DeepSeek-V3.2 前向推理
- 不修改原有 gate-norm 路径
- 通过更强的静态权重代理分数来改进专家保留质量

## 目标

本设计覆盖以下第一阶段目标：

1. 新增一套与现有脚本并行的 REAP-lite 裁剪入口。
2. REAP-lite 路径复用现有 manifest、config rewrite、checkpoint rewrite、report 流程。
3. 专家打分从“仅 gate 范数”升级到“router strength 与 expert weight magnitude 的组合分数”。
4. 为未来 activation-aware 的 `reap_calib` 版本预留 CLI 和代码扩展位。

## 非目标

第一阶段不做以下工作：

- 不实现真正的 activation-aware REAP calibration。
- 不尝试用 CPU 运行完整 DeepSeek-V3.2 前向。
- 不重构现有原始裁剪脚本。
- 不将现有脚本改造成统一 `--scoring-method` 模式。
- 不修改已有产出的 gate-norm 版本目录。

## 总体方案

新增一条与原始裁剪入口平行的 REAP-lite 工具链：

- 保留原入口：
  - `scripts/prune_deepseek_v32.py`
  - `deepseekv32_prune/cli.py`
  - `deepseekv32_prune/selection.py`
- 新增 REAP-lite 入口：
  - `scripts/prune_deepseek_v32_reap_lite.py`
  - `deepseekv32_prune/cli_reap_lite.py`
  - `deepseekv32_prune/selection_reap_lite.py`

新路径只替换专家打分逻辑，其他部分尽量复用现有实现：

- `deepseekv32_prune/manifest.py`
- `deepseekv32_prune/config_ops.py`
- `deepseekv32_prune/rewrite.py`
- `deepseekv32_prune/report.py`

## 设计原则

### 1. 原路径零风险

原始 gate-norm 脚本必须保持完全可用，且其 CLI、默认参数、测试行为都不发生变化。

### 2. REAP-lite 自成一条链路

REAP-lite 的入口、选择逻辑、测试用例独立存在，避免为了统一接口而回头污染已稳定的原始路径。

### 3. 先做静态代理，不做伪 calibration

由于本地无法把完整 DeepSeek-V3.2 拉起做 activation-aware calibration，因此第一阶段只允许依赖 checkpoint 中可直接读取的权重信息。不得将“看起来复杂但本质没跑前向”的伪统计包装成 activation-aware 方法。

## REAP-lite 打分设计

### 总体公式

对每个 expert，定义：

`final_score = normalized(router_score) * normalized(expert_weight_score)`

该分数由两部分组成：

- `router_score`：代表 router 偏好强度
- `expert_weight_score`：代表 expert 自身参数强度

REAP-lite 的目标不是复刻论文中的 activation-aware saliency，而是在不做前向统计的前提下，提供一个比纯 gate-norm 更接近“被选中且有贡献”的静态代理。

### router_score

默认来源仍是 `mlp.gate.weight` 中每个 expert 对应的行向量。

默认指标：

- `l2`：行向量 L2 范数

后续可扩展其他指标，但第一版只保证 `l2`。

### expert_weight_score

对每个 routed expert，读取以下三组权重：

- `mlp.experts.<id>.gate_proj.weight`
- `mlp.experts.<id>.up_proj.weight`
- `mlp.experts.<id>.down_proj.weight`

分别计算其范数，再组合成单个 expert 分数。

第一版默认指标：

- `mean_l2`：三个权重张量的 L2 范数取平均

这样得到的静态分数用于表示该 expert 的参数强度。它不能替代 activation norm，但比只看 router 权重更接近 REAP 的方向。

### 组合方式

第一版默认组合规则：

- 先对 `router_score` 做归一化
- 再对 `expert_weight_score` 做归一化
- 最终取乘积

即：

`final_score = normalize(router_score) * normalize(expert_weight_score)`

默认选择乘积，而不是加权和，原因是：

- 乘积会压低只在单一维度突出、但另一维很弱的专家
- 更符合“既容易被选中，又本身有强度”的保留倾向

### 数值稳定性

归一化需要引入很小的 `eps`，防止全零或极小值情况下出现除零问题。

## 分组与保留规则

REAP-lite 路径仍沿用当前分组语义，不改变 MoE 配置假设：

- 按 `n_group` 将专家视为连续分组
- 每组保留固定数量专家
- `n_group`、`topk_group`、`num_experts_per_tok` 的结构保持与原脚本一致

这意味着 REAP-lite 只升级打分，不改变裁剪后的 routing shape。这样可以继续复用现有 config rewrite 和 vLLM 兼容假设。

## CLI 设计

### 新增入口

新增脚本：

- `scripts/prune_deepseek_v32_reap_lite.py`

新增 CLI 模块：

- `deepseekv32_prune/cli_reap_lite.py`

### 继承的参数

REAP-lite 路径保留与原脚本相同的核心参数：

- `--input-model-dir`
- `--output-dir`
- `--target-routed-experts`
- `--experts-per-group-to-keep`

### 新增的 REAP-lite 参数

第一版新增以下参数：

- `--router-score-metric`，默认 `l2`
- `--expert-score-metric`，默认 `mean_l2`
- `--score-combine`，默认 `mul`
- `--score-eps`，默认一个很小的浮点数

### 预留但不启用的参数

为未来 `reap_calib` 预留以下参数：

- `--calibration-data`
- `--calibration-format`
- `--activation-score-source`

第一版中，如果用户传入这些参数，脚本必须明确报错，提示当前 REAP-lite 版本不支持 activation-aware calibration，而不是默默忽略。

## 产物设计

REAP-lite 产物与原始脚本保持一致：

- `config.json`
- `model.safetensors.index.json`
- safetensors shards
- `tokenizer.json`
- `tokenizer_config.json`
- `generation_config.json`
- `configuration.json`（若输入存在）
- `encoding/`
- `prune_manifest.json`
- `prune_report.md`

同时在 `prune_report.md` 中新增以下信息：

- `selection_method: reap_lite`
- `router_score_metric`
- `expert_score_metric`
- `score_combine`
- 每层每组保留的专家及其得分

## 组件设计

### 1. `selection_reap_lite.py`

职责：

- 读取 gate score 与 expert 权重 score
- 计算专家组合分数
- 按组排序并选择专家
- 返回与现有 `selection.py` 相同的 `LayerSelection`

### 2. `cli_reap_lite.py`

职责：

- 解析 REAP-lite 新参数
- 遍历每个 MoE layer
- 调用 REAP-lite 选择逻辑
- 复用现有 rewrite/config/report 流程
- 对未来 calibration 参数做显式拒绝

### 3. `prune_deepseek_v32_reap_lite.py`

职责：

- 作为最薄的 shell wrapper
- 只负责调用 `deepseekv32_prune.cli_reap_lite.main`

## 错误处理

REAP-lite 脚本至少需要覆盖以下错误：

1. 输入模型目录不存在
2. 缺失 `config.json` 或 `model.safetensors.index.json`
3. 某层 gate 权重存在，但对应 expert 权重缺失
4. 分组不整除
5. 用户传入未实现的 activation-aware 参数
6. 目标 expert 数与分组保留数不匹配

所有错误必须直接失败退出，并给出具体信息。不得静默跳过有问题的层。

## 测试策略

### 单元测试

新增针对 REAP-lite 打分逻辑的测试：

- `router_score` 计算正确
- `expert_weight_score` 计算正确
- 组合分数计算正确
- 分组选择在 toy tensor 上符合预期

### 集成测试

新增 toy safetensors 级别集成测试：

- 新 CLI 能生成 pruned model 目录
- 新 report 中包含 `selection_method: reap_lite`
- 新 manifest 与 config 结构正确

### 回归测试

必须确认：

- 原 `selection.py` 测试不变
- 原 `cli.py` 测试不变
- 原 `scripts/prune_deepseek_v32.py` 入口不变

## 风险与取舍

### 风险

1. REAP-lite 仍然不是 activation-aware 方法，效果提升幅度不确定。
2. 只靠静态权重，可能仍然保留一些“大而不用”的专家。
3. 组合分数的默认归一化和乘积规则未必是最优，但必须先选一个稳定、简单、可复现的版本。

### 当前取舍

- 优先隔离新功能，不动老脚本
- 优先静态代理打分，不做不可执行的 calibration 设计
- 优先保持与现有剪枝产物兼容，不改变 rewrite 路径

## 后续扩展位

未来如果资源允许，可沿当前 REAP-lite 入口扩展为 `reap_calib`：

- 用短 prompt 校准集做 prefill-only 统计
- 将 `expert_weight_score` 替换为 activation-aware score
- 保持输出结构和 rewrite 流程不变

因此本次实现中应显式把“打分来源”和“组合方式”从 CLI 传到选择逻辑，避免后续再拆接口。
