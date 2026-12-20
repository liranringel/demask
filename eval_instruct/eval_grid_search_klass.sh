#!/bin/bash

# Grid search over kl_threshold and top1_threshold

run_eval() {
    local kl_threshold=$1
    local top1_threshold=$2
    
    echo "Running with kl_threshold=$kl_threshold, top1_threshold=$top1_threshold"
    
    PYTHONPATH=. accelerate launch --main_process_port 12334 -m lm_eval \
        --model diffllm \
        --gen_kwargs kl_threshold=$kl_threshold,conf_threshold=$top1_threshold,unmask_strategy=all,kl_history_length=2 \
        --model_args pretrained=../my_dream_with_klass,trust_remote_code=True,max_new_tokens=256,diffusion_steps=256,dtype="bfloat16",temperature=0.1,top_p=0.9,alg="klass" \
        --tasks gsm8k_cot \
        --device cuda \
        --batch_size 1 \
        --num_fewshot 0 \
        --output_path output_grid_search_klass/gsm8k/stop${kl_threshold}_top1${top1_threshold} \
        --log_samples --confirm_run_unsafe_code \
        --apply_chat_template
}


# Grid search
for kl_threshold in 0.02 0.015 0.01 0.005 0.001 0.0003 0.0001 0.00003 0.00001; do
    for top1_threshold in 0.5 0.6 0.7 0.8 0.9; do
        run_eval $kl_threshold $top1_threshold
    done
done