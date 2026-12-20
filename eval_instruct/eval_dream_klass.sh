#!/bin/bash

# Eval over kl_threshold and conf_threshold

run_eval() {
    local kl_threshold=$1
    local conf_threshold=$2
    local task=$3
    local max_new_tokens=$4
    local num_fewshot=$5
    local allow_code_eval=$6

    echo "Running $task with kl_threshold=$kl_threshold, conf_threshold=$conf_threshold"

    local -a env_vars
    env_vars=(PYTHONPATH=.)
    if [[ "$allow_code_eval" == "1" ]]; then
        env_vars=(HF_ALLOW_CODE_EVAL=1 PYTHONPATH=.)
    fi

    env "${env_vars[@]}" accelerate launch --main_process_port 12334 -m lm_eval \
        --model diffllm \
        --gen_kwargs kl_threshold=$kl_threshold,conf_threshold=$conf_threshold,unmask_strategy=all,kl_history_length=2 \
        --model_args pretrained=../my_dream_with_klass,trust_remote_code=True,max_new_tokens=$max_new_tokens,diffusion_steps=$max_new_tokens,dtype="bfloat16",temperature=0.1,top_p=0.9,alg="klass" \
        --tasks $task \
        --device cuda \
        --batch_size 1 \
        --num_fewshot $num_fewshot \
        --output_path output_dream_klass/$task/stop${kl_threshold}_top1${conf_threshold} \
        --log_samples --confirm_run_unsafe_code \
        --apply_chat_template
}

tasks=(mmlu_pro gsm8k_cot humaneval_instruct mbpp_instruct)
max_new_tokens=(128 256 768 1024)
num_fewshot=(4 0 0 0)
allow_code_eval=(0 0 1 1)


for i in "${!tasks[@]}"; do
    run_eval 0.0003 0.9 "${tasks[$i]}" "${max_new_tokens[$i]}" "${num_fewshot[$i]}" "${allow_code_eval[$i]}"
done
