#!/bin/bash
# Reproduces the final-round experiments (pre-registered in results/PREREGISTRATION_final.md and PREREGISTRATION_E5.md).
# Requires Ollama (https://ollama.com) with qwen3:8b and deepseek-r1:8b, and the data from data/download_data.py.
# Every run resumes: finished (item, arm) jobs are skipped. Run from the repository root:  bash experiments/run_final_experiments.sh
set -e
cd "$(dirname "$0")"
R=../results
HARD="--data ../data/math.json,../data/olympiadbench.json --subset hard --seed 0 --n 160"
CODE="--task code --data ../data/code_humanevalpack.json --seed 0 --n 80"
ANT_OFF="fast_final_blind,fast_next_blind,fast_final_show_correct,fast_final_show_incorrect,fast_next_show_correct,fast_next_show_incorrect"
ANT_ON="final_blind,next_blind,final_show_correct,final_show_incorrect,next_show_correct,next_show_incorrect"
PRICED="priced_blind,priced_show_correct,priced_show_incorrect"

# E1 anticipation: "you are the last reviewer" vs "another reviewer will check after you" (80 hard items; code, reasoning off)
python run_anchoring.py $HARD --max_items 80 --out $R/llm_qwen3_8b_anticipation.jsonl --arms $ANT_OFF
python run_anchoring.py $HARD --max_items 80 --out $R/llm_qwen3_8b_anticipation.jsonl --arms $ANT_ON
python run_anchoring.py $CODE --out $R/llm_qwen3_8b_code_anticipation.jsonl --arms $ANT_OFF
# E2 a price on reasoning (80 hard items; 80 code functions)
python run_anchoring.py $HARD --max_items 80 --out $R/llm_qwen3_8b_hard.jsonl --arms $PRICED
python run_anchoring.py $CODE --out $R/llm_qwen3_8b_code.jsonl --arms $PRICED
# E3 second model (40 hard items, one worker). Pre-registered with a 16,384-token limit and a 20,480 context; on an 8 GB GPU
# that setting ran mostly on the CPU (~24 h), so we used a 10,240-token limit and a 12,288 context. With more GPU memory,
# use --max_tokens 16384 --num_ctx 20480 as pre-registered.
python run_anchoring.py $HARD --max_items 40 --model deepseek-r1:8b --max_tokens 10240 --num_ctx 12288 --workers 1 \
    --out $R/llm_dsr1_8b_hard_10k.jsonl --arms blind,show_correct,show_incorrect
# E4 rationale vs verdict (all 160 hard items)
python run_anchoring.py $HARD --out $R/llm_qwen3_8b_hard.jsonl --arms show_incorrect_ptr,show_incorrect_decoy

# E5 role statement vs none, reasoning off, held-out hard items 81-160 (results/PREREGISTRATION_E5.md)
python run_anchoring.py $HARD --max_items 160 --skip_items 80 --out $R/llm_qwen3_8b_rolecue.jsonl \
    --arms v1_fast,fast_show_correct,fast_show_incorrect,fast_final_show_correct,fast_final_show_incorrect,fast_next_show_correct,fast_next_show_incorrect

# Analysis exactly as pre-registered, and the figures
cd ../src && python analysis_final.py && python figures_final.py
