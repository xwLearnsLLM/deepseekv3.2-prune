MODEL_PATH          = "/root/wangxuan/deepseekv3.2-prune/models/reap345b-pruned-64e/"
MAX_GENERATE_TOKENS = 32
MAX_MODEL_LEN       = 1024
GPU_UTILIZATION     = 0.95
TP_SIZE             = 2
ENFORCE_EAGER       = True
PROMPT_COUNT = 3
INPUT_JSONL  = "./run_vllm/multifieldqa_en.jsonl"

import importlib.util
from pathlib import Path
from time import perf_counter

import vllm

print(f'import [nano]vllm from path {vllm.__path__}')


def load_encode_messages(model_path: str):
    encoding_path = Path(model_path) / "encoding" / "encoding_dsv32.py"
    spec = importlib.util.spec_from_file_location("deepseek_v32_encoding", encoding_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"failed to load official encoding from {encoding_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.encode_messages


def build_chat_prompts(
    prompts: list[str],
    encode_messages_fn=None,
) -> list[str]:
    if encode_messages_fn is None:
        encode_messages_fn = load_encode_messages(MODEL_PATH)
    return [
        encode_messages_fn(
            [{"role": "user", "content": prompt}],
            thinking_mode="chat",
            drop_thinking=True,
            add_default_bos_token=True,
        )
        for prompt in prompts
    ]



if __name__ == '__main__':

    prompts = [
        'Introduce basic knowledge Large language model.',
        'calculate 5 + 2 + 3 * 4 = ??',
        'list all prime numbers <100',
        'If the hit rate of a single missile attacking a target is 70%, then the hit rate of three missiles attacking the same target is ?',
        'If a train leaves at 3 PM and takes 2 hours to arrive, it will arrive at ?',
        'The capital city of China is ?',
        'If Sarah is taller than Mike. Mike is shorter than Tom, Tom is shorter than Jerry. Then the tallest person is ?',
        'What comes next in the sequence: 1, 2, 3, 5, 8, 13, ... ?',
        'Is "Attention is all you need" grammatically correct in standard English?',
        '介绍大语言模型相关的基础知识',
        '计算 5 + 2 + 3 * 4 = ??',
        '列出所有小于100的质数',
        '如果单发导弹打一个目标的命中率是70%，3发导弹都打这个目标的命中率是？',
        '如果一个火车在下午3点触发，要花费2.5小时到达，那么到达时间是？',
        '中国的首都是？',
        '如果小明比小强个子高，小强比小黄个子低，小黄比小红个子低，那么这四个人中个子最高的是？',
        '1, 2, 3, 5, 8, 13, ... 这个数列的后续数字是?',
        '"Attention is all you need" 这句英语在语法上是否正确?',
    ]

    # prompts = []
    # with open(INPUT_JSONL, 'r', encoding='utf-8') as f:
    #     for line in f:
    #         data = json.loads(line.strip())
    #         context  = data["context"]
    #         context = context[:MAX_MODEL_LEN*2]
    #         question = data["input"]
    #         new_prompt = f'read following passages and answer questions.\n\npassage: {context}\n\nquestion: {question}\n\nanswer: '   # dureader 的提示词
    #         prompts.append(new_prompt)
    #         print(new_prompt[:30])
    #         if len(prompts) >= PROMPT_COUNT : break 


    llm = vllm.LLM(
        model                  = MODEL_PATH,
        max_num_seqs           = 128,
        max_num_batched_tokens = MAX_MODEL_LEN,
        max_model_len          = MAX_MODEL_LEN,
        gpu_memory_utilization = GPU_UTILIZATION,
        tensor_parallel_size   = TP_SIZE,
        enforce_eager          = ENFORCE_EAGER
    )

    sampling_params = vllm.SamplingParams(
        temperature=0.2,
        top_p=0.95,
        repetition_penalty=1.08,
        max_tokens=64,
        ignore_eos=False,
    )

    chat_prompts = build_chat_prompts(prompts)

    e2e_start_time = perf_counter()
    outputs = llm.generate(chat_prompts, sampling_params)
    e2e_latency = perf_counter() - e2e_start_time
    print(f'llm.generate {len(prompts)} requests, e2e latency = {e2e_latency} sec')

    for (i, (prompt, output)) in enumerate(zip(prompts, outputs)) :
        output = output.outputs[0].text
        print(f"Prompt  {i}: {repr(prompt)}")
        print(f"Response{i}: {repr(output)}")
    print(f'======================================================================\n')

