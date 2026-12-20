#!/bin/bash

# Grid search over stop_threshold and top1_threshold

run_eval() {
    local stop_threshold=$1
    local top1_threshold=$2
    
    echo "Running with stop_threshold=$stop_threshold, top1_threshold=$top1_threshold"
    
    PYTHONPATH=. accelerate launch --main_process_port 12334 -m lm_eval \
        --model diffllm \
        --gen_kwargs stop_threshold=$stop_threshold,top1_threshold=$top1_threshold \
        --model_args pretrained=../my_dream_with_dependency_predictor,trust_remote_code=True,max_new_tokens=256,diffusion_steps=256,dtype="bfloat16",temperature=0.1,top_p=0.9,alg="learned_tv" \
        --tasks gsm8k_cot \
        --device cuda \
        --batch_size 1 \
        --num_fewshot 0 \
        --output_path output_grid_search_dream/gsm8k/stop${stop_threshold}_top1${top1_threshold} \
        --log_samples --confirm_run_unsafe_code \
        --apply_chat_template
}


# Grid search
for top1_threshold in 0.9 0.7 0.5 0.3 0.1; do
    for stop_threshold in 0.5 0.4 0.3 0.2 0.1 0.08 0.06 0.04 0.02 0.01 0.003 0.001; do
        run_eval $stop_threshold $top1_threshold
    done
done
