# CPS 575 extension: self vs teacher distillation on MATH train

Question: with the SAME math problems, does the source of the math solution (training target) matter?
Three conditions continue training from the SFT baseline `balanced_20k_step_750`:
human-written MATH solutions, self-distilled solutions, and teacher-distilled solutions.

## Pipeline (run from the project root, venv active)

```bash
# 1. MATH train problems (jeggers/competition_math, original, train split only).
#    Decontaminated against MATH-500: exact match + 13-gram overlap -> 7,405 of 7,500 kept.
python extension/prepare_math_train.py

# 2a. Self-distillation: SFT baseline samples 4 solutions per problem (T=0.8, max 4096 tokens, role_colon).
python extension/generate_distill.py \
  --checkpoint_path "tinker://c13ae19c-4793-58d4-95b2-53c855738211:train:0/sampler_weights/balanced_20k_step_750" \
  --output_dir outputs/distill_step750

# 2b. Teacher distillation: Qwen/Qwen3.5-9B (thinking off) samples 2 solutions per problem.
python extension/generate_distill.py --teacher_model Qwen/Qwen3.5-9B --samples_per_problem 2 \
  --output_dir outputs/distill_teacher
#    Both keep only solutions that are correct under the official MATH-500 grading rules,
#    end cleanly, and contain no <think>; at most 2 per problem.

# 3. Three controlled mixtures: the same 4,000 problems (solved by both self and teacher)
#    + the same 2,000 IF and 2,000 code replay rows (validation rows excluded).
python extension/build_distill_mix.py      # -> data/extension/{human,self,teacher}_mix.jsonl

# 4. Continue training from the baseline training state (identical hyperparameters).
for c in human self teacher; do
  python train_sft.py --train_data data/extension/${c}_mix.jsonl --output_dir outputs/ext_${c} \
    --checkpoint_name ext_${c} --batch_size 16 --lr 5e-5 --max_length 4096 --save_every 250 \
    --init_from "tinker://c13ae19c-4793-58d4-95b2-53c855738211:train:0/weights/balanced_20k_step_750"
done

# 5. Evaluate all four with the official scripts (default settings).
python -m evaluation.eval_all --checkpoint_path "<sampler path>" --base_model Qwen/Qwen3.5-9B-Base \
  --output_path outputs/ext_results/<name>_results.json
```

## Results (official eval scripts, temperature 0, role_colon)

| Model | Math target source | IFEval | MATH-500 | MBPP |
|---|---|---:|---:|---:|
| SFT baseline (step 750) | none | 80.25 | 79.80 | 75.49 |
| ext_human | human-written MATH solutions + ANSWER line | 75.33 | 58.20 | 75.49 |
| ext_self | self-distilled, verified correct | 76.49 | 79.40 | 76.26 |
| ext_teacher | Qwen3.5-9B distilled, verified correct | 79.52 | 88.20 | 75.49 |

Published checkpoints:
- baseline: `tinker://c13ae19c-4793-58d4-95b2-53c855738211:train:0/sampler_weights/balanced_20k_step_750`
- ext_human: `tinker://52e2decc-a020-576d-8ba6-264816824433:train:0/sampler_weights/ext_human`
- ext_self: `tinker://5a544462-e348-5504-81e4-47cbf98f7159:train:0/sampler_weights/ext_self`
- ext_teacher: `tinker://d9034261-520e-559f-ba77-68ec14abb2e9:train:0/sampler_weights/ext_teacher`

Generation statistics: `outputs/distill_step750/stats.json`, `outputs/distill_teacher/stats.json`.
Exact training mixtures: `data/extension/*_mix.jsonl` (problem IDs in `math_problem_ids.json`).

Code reuse: `train_sft.py` is the team SFT script (added `--init_from`); answer grading reuses
`inspect_evals.math` utilities, matching `evaluation/math_scorer.py`. Scripts were written with AI assistance (Claude).
