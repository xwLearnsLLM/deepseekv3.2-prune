# DeepSeek-V3 REAP-345B Forward-Only Calibration Design

## 背景

当前工作区已经有两条 expert pruning 路径：

- `prune_deepseek_v32.py`：基于 gate 行向量范数的静态裁剪
- `prune_deepseek_v32_reap_lite.py`：基于 router score 和 expert weight magnitude 的静态代理裁剪

这两条路径都不依赖 activation-aware calibration。用户当前的新目标是在不安装新依赖、且尽量只占用单张 H20 的前提下，为 `cerebras/DeepSeek-V3.2-REAP-345B-A37B` 增加一条 **forward-only calibration** 路径，用于生成更接近 REAP 的 expert saliency 和后续 pruning manifest。

模型目录固定为：

- `/home/models/DeepSeek-V3.2-REAP-345B-A37B`

该目录仅有读权限，且当前机器上 GPU 经常只会间歇性空出单卡，因此设计必须优先满足：

1. 可以在单卡上运行
2. 不需要把完整 345B checkpoint 常驻 GPU
3. 只做 prefill/forward，不做生成

## 目标

第一阶段目标如下：

1. 新增一套独立的 forward-only calibration 脚本，不修改现有 pruning 脚本行为
2. 允许输入一个 `jsonl` calibration 数据文件，每行至少包含 `prompt` 或 `messages`
3. 使用官方 DeepSeek chat encoding，将样本编码为 token ids
4. 通过 **单卡分层流式前向** 累积每层每个 routed expert 的 saliency
5. 输出：
   - `expert_saliency.pt`
   - `expert_saliency.json`
   - `prune_manifest.json`
   - `calibration_report.md`

## 非目标

第一阶段不做以下事情：

- 不实际运行生成
- 不对 vLLM 做任何修改
- 不把 calibration 直接并入已有 pruning CLI
- 不支持多卡并行 calibration
- 不尝试用 CPU 完整前向 345B 模型
- 不实现训练或微调恢复

## 总体架构

新增一条独立链路：

- `scripts/calibrate_deepseek_v3_reap345b.py`
- `deepseekv32_prune/calib_data.py`
- `deepseekv32_prune/calib_encode.py`
- `deepseekv32_prune/calib_saliency.py`
- `deepseekv32_prune/calib_streaming.py`
- `deepseekv32_prune/calib_cli.py`

职责划分：

### `calib_data.py`

- 读取 `jsonl`
- 解析每行样本
- 接受以下最小输入格式：
  - `{"prompt": "..."}`
  - `{"messages": [...]}`
- 可选兼容 `{"input": "..."}` 作为字符串 prompt

### `calib_encode.py`

- 从模型目录动态加载官方 `encoding/encoding_dsv32.py`
- 对字符串 prompt 封装成单轮 `user` 消息
- 对 `messages` 原样走官方 `encode_messages`
- 再用本地 tokenizer 转成 token ids

### `calib_saliency.py`

- 定义 saliency 累积器
- 维护每层每 expert 的统计量
- 根据累计分数构建 `prune_manifest.json`

### `calib_streaming.py`

- 实现单卡分层流式前向
- 一次只把 embedding 或当前 decoder layer 放到 GPU
- 用官方 `transformers` DeepSeek-V3 layer 实现，不手写 attention/MLP 算子

### `calib_cli.py`

- 解析 CLI 参数
- 串联数据读取、编码、流式前向、saliency 导出和 manifest 导出

## Calibration 统计定义

统计对象仅限 routed experts，不统计 shared experts。

对每个 MoE 层、每个 expert，累计以下量：

- `router_weight_sum`
- `activation_norm_sum`
- `reap_score_sum`
- `selected_token_count`

其中：

- `router_weight_sum`：该 expert 被 top-k 选中时，对应的 router 权重累计和
- `activation_norm_sum`：该 expert 原始输出向量的 `L2 norm` 累计和
- `reap_score_sum`：`router_weight * ||expert_output||_2` 的累计和
- `selected_token_count`：该 expert 实际被选中的 token 数

最终主排序分数定义为：

`saliency = reap_score_sum / max(selected_token_count, 1)`

同时保留原始累计量，便于后续试验其他排序规则。

## 单卡分层流式前向

### 核心策略

不整模加载，不整模常驻 GPU。流程如下：

1. 先读取并编码全部样本
2. 将样本按 batch 组织并保存在 CPU
3. 只加载 `embed_tokens` 到 GPU，得到每个 batch 的初始 hidden states
4. hidden states 回写到 CPU
5. 对每一层：
   - 从 safetensors shard 中读取当前层权重
   - 实例化官方 `DeepseekV3DecoderLayer(config, layer_idx)`
   - 将当前层搬到 GPU
   - 对所有 batch 依次前向
   - 统计该层 MoE saliency
   - 输出 hidden states 回写 CPU
   - 释放该层显存

### 为什么选这种方式

与“按 batch 加载全层很多次”相比，这种方式会更多占用 CPU 内存来保存各 batch 的中间 hidden states，但可以显著减少反复加载层权重的次数，更符合单卡慢速运行但尽量稳定的目标。

### CPU 内存边界

该设计默认服务于几十到几百条短样本。脚本必须提供：

- `--max-samples`
- `--batch-size`
- `--max-seq-len`

由用户用这些参数控制 CPU hidden state 占用。

## Observer 设计

不 monkey-patch 整个模型，只对 MoE 模块做局部替换。

新增一个薄包装 observer，用来复用官方：

- `gate`
- `experts`
- `shared_experts`

其前向逻辑与官方 `DeepseekV3MoE.forward()` 保持一致，只额外在 routed expert 的 `expert_output` 处采集：

- expert output norm
- 对应 top-k router weight

这样有几个目的：

1. 不改变路由逻辑
2. 不碰 attention 路径
3. 统计点与 REAP 定义尽可能贴近
4. 后续替换分数公式时改动面小

## 权重加载策略

使用本地 `transformers` 的官方 `DeepseekV3DecoderLayer`、`DeepseekV3RotaryEmbedding` 等类。

权重加载使用 safetensors index 做 prefix 过滤：

- `model.embed_tokens.*`
- `model.layers.{layer_idx}.*`
- 可选 `model.norm.*`

要求：

1. 只加载当前子模块所需权重
2. 缺失任何必要权重必须立刻报错
3. 模块实例化尽量使用 `meta` 初始化再 `assign=True` 装载，避免不必要的随机参数分配

## CLI 设计

建议入口：

```bash
python3 scripts/calibrate_deepseek_v3_reap345b.py \
  --model-dir /home/models/DeepSeek-V3.2-REAP-345B-A37B \
  --data-jsonl /path/to/calib.jsonl \
  --output-dir /root/wangxuan/deepseekv3.2-prune/artifacts/reap345b-calib \
  --target-routed-experts 64 \
  --experts-per-group-to-keep 8 \
  --max-samples 128 \
  --batch-size 4 \
  --max-seq-len 1024 \
  --device cuda:1 \
  --dtype bfloat16
```

必要参数：

- `--model-dir`
- `--data-jsonl`
- `--output-dir`
- `--target-routed-experts`
- `--experts-per-group-to-keep`

资源控制参数：

- `--max-samples`
- `--batch-size`
- `--max-seq-len`
- `--device`
- `--dtype`

## 输出设计

### `expert_saliency.pt`

保存原始张量统计，至少包括：

- `reap_score_sum`
- `router_weight_sum`
- `activation_norm_sum`
- `selected_token_count`

### `expert_saliency.json`

保存便于人读的摘要：

- 每层每 expert 的最终 saliency
- 每层 top experts 摘要

### `prune_manifest.json`

沿用当前 pruning 项目的分组语义：

- 按 `n_group` 连续分组
- 每组内按 saliency 排序
- 每组保留固定数量 experts

### `calibration_report.md`

记录：

- 输入模型
- 输入数据文件
- 样本数
- batch size
- max seq len
- target experts
- 每层保留列表
- 统计摘要

## 错误处理

脚本至少要覆盖以下错误：

1. 模型目录不存在
2. 缺失 `config.json` 或 `model.safetensors.index.json`
3. `jsonl` 文件不存在
4. 某条样本没有 `prompt` / `messages` / `input`
5. 样本编码后为空
6. 样本长度超过 `max_seq_len`
7. 某层缺权重
8. `target_routed_experts != n_group * experts_per_group_to_keep`
9. 指定 device 不可用

所有这些错误都必须直接失败退出，并给出明确说明。

## 测试策略

### 单元测试

新增测试覆盖：

- `jsonl` 样本解析
- prompt/message 编码封装
- saliency 累积公式
- 分组选 expert 生成 manifest

### 轻量集成测试

使用 toy MoE/假 observer 测试：

- 累积 router weight 和 activation norm
- 最终 saliency 和 manifest 是否符合预期

### 不做的测试

第一阶段不做：

- 真 345B checkpoint 前向测试
- 真 GPU integration test

## 已知取舍

1. 单卡分层流式前向一定会慢
2. 保存全部 batch 的 CPU hidden states 会占一部分内存
3. 这版优先稳定性，不追求吞吐
4. 这版只实现 prefill-only calibration，不涉及 decode 路径

## 后续扩展

后续若这版脚本能稳定跑通，可继续扩展：

1. 多卡 batch 并行 calibration
2. 数据集混合采样策略
3. saliency 归一化变体
4. 与现有 pruning CLI 的串联入口
