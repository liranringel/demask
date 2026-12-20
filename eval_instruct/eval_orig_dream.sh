#!/bin/bash

run_eval() {
    local alg=$1
    local task=$2
    local max_new_tokens=$3
    local num_fewshot=$4
    local allow_code_eval=$5
    local tokens_per_step=$6

    local diffusion_steps=$((max_new_tokens / tokens_per_step))

    echo "Running $task with orig dream baseline (alg=$alg, tokens_per_step=$tokens_per_step, diffusion_steps=$diffusion_steps)"

    local -a env_vars
    env_vars=(PYTHONPATH=.)
    if [[ "$allow_code_eval" == "1" ]]; then
        env_vars=(HF_ALLOW_CODE_EVAL=1 PYTHONPATH=.)
    fi

    env "${env_vars[@]}" accelerate launch --main_process_port 12334 -m lm_eval \
        --model diffllm \
        --model_args pretrained=../my_orig_dream_with_eos,trust_remote_code=True,max_new_tokens=$max_new_tokens,diffusion_steps=$diffusion_steps,dtype="bfloat16",temperature=0.1,top_p=0.9,alg="$alg" \
        --tasks $task \
        --device cuda \
        --batch_size 1 \
        --num_fewshot $num_fewshot \
        --output_path output_orig_dream/$tokens_per_step/$alg/$task \
        --log_samples --confirm_run_unsafe_code \
        --apply_chat_template
}

algs=(entropy token_order top1)
tasks=(mmlu_pro gsm8k_cot humaneval_instruct mbpp_instruct)
max_new_tokens=(128 256 768 1024)
num_fewshot=(4 0 0 0)
allow_code_eval=(0 0 1 1)
tokens_per_step_values=(1 2)

for i in "${!tasks[@]}"; do
    for alg in "${algs[@]}"; do
        for tps in "${tokens_per_step_values[@]}"; do
            run_eval "$alg" "${tasks[$i]}" "${max_new_tokens[$i]}" "${num_fewshot[$i]}" "${allow_code_eval[$i]}" "$tps"
        done
    done
done
