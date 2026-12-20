#!/bin/bash

# Grid search over stop_threshold and top1_threshold

run_eval() {
    local stop_threshold=$1
    local top1_threshold=$2
    local task=$3
    local max_new_tokens=$4
    local num_fewshot=$5
    local allow_code_eval=$6

    echo "Running $task with stop_threshold=$stop_threshold, top1_threshold=$top1_threshold"

    local -a env_vars
    env_vars=(PYTHONPATH=.)
    if [[ "$allow_code_eval" == "1" ]]; then
        env_vars=(HF_ALLOW_CODE_EVAL=1 PYTHONPATH=.)
    fi

    env "${env_vars[@]}" accelerate launch --main_process_port 12334 -m lm_eval \
        --model diffllm \
        --gen_kwargs stop_threshold=$stop_threshold,top1_threshold=$top1_threshold \
        --model_args pretrained=../my_dream_with_dependency_predictor,trust_remote_code=True,max_new_tokens=$max_new_tokens,diffusion_steps=$max_new_tokens,dtype="bfloat16",temperature=0.1,top_p=0.9,alg="learned_tv" \
        --tasks $task \
        --device cuda \
        --batch_size 1 \
        --num_fewshot $num_fewshot \
        --output_path output_dream/$task/stop${stop_threshold}_top1${top1_threshold} \
        --log_samples --confirm_run_unsafe_code \
        --apply_chat_template
}

tasks=(mmlu_pro gsm8k_cot humaneval_instruct mbpp_instruct)
max_new_tokens=(128 256 768 1024)
num_fewshot=(4 0 0 0)
allow_code_eval=(0 0 1 1)


for i in "${!tasks[@]}"; do
    run_eval 0.04 0.9 "${tasks[$i]}" "${max_new_tokens[$i]}" "${num_fewshot[$i]}" "${allow_code_eval[$i]}"
done
