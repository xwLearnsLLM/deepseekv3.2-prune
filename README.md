

该仓用来做 Deepseekv3.2 专家裁剪，并保留模型的一定基础能力，不会说乱码。



## 专家热度统计和裁剪策略生成

运行以下命令，生成模型裁剪策略文件 /root/wangxuan/deepseekv3.2-prune/model_prune_manifests/reap345b-calib-64e/ 。
该命令会使用一张卡运行dsv3.2（权重卸载和加载，因此单张卡也能推），做专家热度统计，并生成裁剪到32个专家的方案。

```
export PYTHONPATH=/root/wangxuan/deepseekv3.2-prune/

python3 scripts/calibrate_deepseek_v3_reap345b.py   --model-dir /home/models/DeepSeek-V3.2-REAP-345B-A37B --data-jsonl /root/wangxuan/deepseekv3.2-prune/run_vllm/multifieldqa_en.jsonl --output-dir /root/wangxuan/deepseekv3.2-prune/model_prune_manifests/reap345b-calib-32e/ --target-routed-experts 32 --experts-per-group-to-keep 4 --max-samples 128 --batch-size 4 --max-seq-len 1024 --device cuda:0
```

其中：

- /home/models/DeepSeek-V3.2-REAP-345B-A37B 是原始模型目录。注意：我是从 https://huggingface.co/cerebras/DeepSeek-V3.2-REAP-345B-A37B 开始裁的，因为他已经把256个专家浓缩成了128个专家，裁剪后降智更少。
- /root/wangxuan/deepseekv3.2-prune/model_prune_manifests/reap345b-calib-32e/ 是要输出的裁剪策略目录
- /root/wangxuan/deepseekv3.2-prune/run_vllm/multifieldqa_en.jsonl 是使用的校准数据集。实测这里如果用纯英文数据集，则模型保留的中文能力较差。如果用纯中文数据集，则模型的英文、中文能力都较差，怀疑可能是 DeepSeek-V3.2-REAP-345B-A37B 这个模型本身中文能力就较差。
- --target-routed-experts 32   是裁剪后的专家数量
- --experts-per-group-to-keep 4 最好是 --target-routed-experts 的八分之一
- --device cuda:0 是使用的卡号



## 执行模型裁剪

然后再 scripts/prune.py 脚本执行实际的模型裁剪。

请打开 scripts/prune.py ，修改：

```
N_EXPS     = 32                # 裁剪到多少专家数
source_dir = Path("/home/models/DeepSeek-V3.2-REAP-345B-A37B")       # 原始模型权重目录
calib_dir  = Path("/root/wangxuan/deepseekv3.2-prune/model_prune_manifests/reap345b-calib-32e")   # 上一步生成的裁剪策略
output_dir = Path("/root/wangxuan/deepseekv3.2-prune/models/reap345b-pruned-32e")  # 裁剪后的模型权重存放地址
```

然后运行：

```
export PYTHONPATH=/root/wangxuan/deepseekv3.2-prune/

python scripts/prune.py
```



## 用 vLLM 运行模型

我这里用了 vLLM 0.17.0 推理框架, H20 双卡 TP2 拉起了裁剪后的模型。

需要现在脚本 run_vllm/run.py 里面修改模型路径。

```
CUDA_VISIBLE_DEVICES=0,1 python run_vllm/run.py   # 注意脚本里 TP_SIZE = 2，代表双卡TP2拉起。可以根据实际需要改
```

