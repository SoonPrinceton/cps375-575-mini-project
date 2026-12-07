"""Synchronous math GRPO from a saved SFT checkpoint, with token-cost guards.

Group-standardized outcome advantages, token-wise clipped PPO, sequence-mean
aggregation, and optional frozen-SFT KL reward shaping (Cookbook implementation).
No critic or learned reward model. See README.md for data and reproduction.
"""
import argparse
import asyncio
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import threading
import time

import certifi
import numpy as np
import tinker
from tinker import TensorData, types
from tinker_cookbook import renderers
from tinker_cookbook.rl.metrics import incorporate_kl_penalty
from tinker_cookbook.utils.cost_estimation import (
    CostTracker, TokenUsage, fetch_model_pricing,
)
from dotenv import load_dotenv
from evaluation.renderer_utils import strip_thinking

MODEL = "Qwen/Qwen3.5-9B-Base"
SOURCE = "tinker://c13ae19c-4793-58d4-95b2-53c855738211:train:0/weights/balanced_20k_step_1250"
LOG = logging.getLogger("grpo")


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")
    tmp.replace(path)


def read_rows(path):
    # JSON strings may contain Unicode line separators; only literal LF ends
    # a JSONL record. str.splitlines() would split inside those valid strings.
    with Path(path).open() as f:
        return [json.loads(s) for s in f if s.strip()]


def normalized_advantages(rewards):
    r = np.asarray(rewards, dtype=np.float64)
    if not np.isfinite(r).all():
        raise ValueError("Nonfinite rewards")
    std = float(r.std(ddof=0))
    return np.zeros_like(r) if std < 1e-8 else (r - r.mean()) / (std + 1e-8)


def numeric_answer(text):
    text = text.strip().replace(",", "").replace("\\,", "")
    text = text.strip(" $")
    if text.startswith("\\boxed{") and text.endswith("}"):
        text = text[7:-1]
    text = re.sub(r"\\(?:d?frac)\{(-?[\d.]+)\}\{(-?[\d.]+)\}", r"\1/\2", text)
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:/[+-]?\d+(?:\.\d*)?)?", text):
        raise ValueError("Not a single numeric answer")
    return Fraction(text)


def correctness(text, gold):
    answers = re.findall(r"(?im)^\s*ANSWER:\s*(.+?)\s*$", strip_thinking(text))
    if not answers:
        return 0.0
    answer = answers[-1].strip()
    try:
        gold_numeric = numeric_answer(gold)
    except (ValueError, ZeroDivisionError):
        # Harder competition-math answers may be symbolic. Parsing/scoring runs
        # on the main thread, so math_verify's signal timeouts remain effective.
        try:
            from math_verify import parse, verify
            return float(bool(verify(parse(f"${gold}$"), parse(f"${answer}$"))))
        except Exception:
            return 0.0
    try:
        return float(numeric_answer(answer) == gold_numeric)
    except (ValueError, ZeroDivisionError):
        return 0.0


def build_datum(prompt, completion, old_logprobs, advantage):
    if not completion or len(completion) != len(old_logprobs):
        raise ValueError("Missing or misaligned completion logprobs")
    prefix = len(prompt) - 1
    tokens = prompt + completion
    n = len(tokens) - 1
    assert prefix >= 0 and n == prefix + len(completion)
    return tinker.Datum(
        model_input=types.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": TensorData.from_numpy(np.asarray(tokens[1:], dtype=np.int64)),
            "logprobs": TensorData.from_numpy(np.asarray([0.0] * prefix + list(old_logprobs), dtype=np.float32)),
            "advantages": TensorData.from_numpy(np.asarray([0.0] * prefix + [float(advantage)] * len(completion), dtype=np.float32)),
            "mask": TensorData.from_numpy(np.asarray([0.0] * prefix + [1.0] * len(completion), dtype=np.float32)),
        },
    )


def within_budget(rates, usage, prospective, cap):
    return rates.estimate_usd(usage + prospective) <= cap


def usage_for_response(response, prompt_len, count):
    hits = min(prompt_len, int(getattr(response, "prompt_cache_hit_tokens", 0) or 0))
    return TokenUsage(
        sampled=sum(len(s.tokens) for s in response.sequences),
        prefill_cached=hits + (count - 1) * prompt_len,
        prefill_uncached=prompt_len - hits,
    )


def validate_baseline(path, checkpoint_path):
    path=Path(path)
    cached=json.loads(path.read_text())
    expected={'renderer_name':'role_colon','temperature':0.0,'top_p':1.0,'max_tokens':{'ifeval':1024,'math500':4096,'mbpp':4096},'limit':None}
    if cached.get('checkpoint_path')!=checkpoint_path or cached.get('base_model')!=MODEL or cached.get('settings')!=expected:
        raise ValueError('Cached SFT evaluation has mismatched checkpoint or settings')
    for task,n in [('ifeval',541),('math500',500),('mbpp',257)]:
        if len(cached.get(task,{}).get('samples',[]))!=n:raise ValueError('Cached SFT evaluation is incomplete')
    provenance=path.parent/'evaluation_source_hashes.json'
    if not provenance.exists():raise ValueError('Cached SFT evaluation is missing scorer provenance')
    for name,digest in json.loads(provenance.read_text()).items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Evaluation source changed since cached baseline: {name}')
    return cached


async def main(args):
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    load_dotenv()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    status = {"phase": "initializing", "optimizer_steps": 0, "source_checkpoint": args.checkpoint_path}
    status['previous_experiments_upper_estimate_usd'] = args.prior_cost_usd

    def update(**kw):
        status.update(kw)
        write_json(out / "status.json", status)

    update()
    write_json(out / "config.json", vars(args))
    subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=(out / "dependencies.txt").open("w"), check=True)
    manifest = Path(args.data_dir) / "manifest.json"
    write_json(out / "data_manifest.json", json.loads(manifest.read_text()))
    source_files=["train_grpo.py", "prepare_grpo_data.py", "prepare_grpo_round2_data.py", "grpo_rewards.py", "evaluation/eval_all.py", "evaluation/eval_ifeval.py", "evaluation/eval_math.py", "evaluation/eval_code.py", "evaluation/math_scorer.py", "evaluation/renderer_utils.py"]
    write_json(out / "source_hashes.json", {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in source_files if Path(p).is_file()})
    (out/'source_snapshot').mkdir()
    for name in source_files:
        if Path(name).is_file():
            target=out/'source_snapshot'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(name,target)
    rates = fetch_model_pricing(MODEL)
    if rates is None:
        raise RuntimeError("Pricing unavailable: refusing to train without a USD budget guard")
    write_json(out / "pricing.json", asdict(rates))
    tracker = CostTracker(rates)
    rng = random.Random(args.seed)
    train = read_rows(Path(args.data_dir) / "train.jsonl")
    dev = read_rows(Path(args.data_dir) / "dev.jsonl")[:args.dev_size]
    hard_train = []
    selected_files = ['train.jsonl','dev.jsonl']
    if args.include_hard_math:
        hard_train = read_rows(Path(args.data_dir) / 'math_train.jsonl')
        hard_dev = read_rows(Path(args.data_dir) / 'math_dev.jsonl')
        dev = dev[:args.dev_size//2] + hard_dev[:args.dev_size-args.dev_size//2]
        selected_files += ['math_train.jsonl','math_dev.jsonl']
    write_json(out/'selected_data.json',{'files':{name:hashlib.sha256((Path(args.data_dir)/name).read_bytes()).hexdigest() for name in selected_files},'gsm_train':len(train),'hard_math_train':len(hard_train),'development':len(dev),'hard_math_fraction_per_batch':0.5 if hard_train else 0.0})
    if not train or not dev:
        raise ValueError("Empty train/development pool")
    if len(dev)!=args.dev_size:
        raise ValueError(f'Requested {args.dev_size} development questions, found {len(dev)}')
    if {r['question'].strip() for r in train+hard_train} & {r['question'].strip() for r in dev}:
        raise ValueError("Train/dev overlap")
    if args.baseline_results:
        validate_baseline(args.baseline_results,args.checkpoint_path.replace('/weights/','/sampler_weights/'))
    service = tinker.ServiceClient(user_metadata={"recipe": "math_grpo_step1250", "seed": str(args.seed)})
    tc = await asyncio.wait_for(service.create_training_client_from_state(args.checkpoint_path, base_model=MODEL), 180)
    info = tc.get_info()
    update(phase="loaded", model_id=info.model_id, base_model=info.model_data.model_name, lora_rank=info.lora_rank)
    tokenizer = tc.get_tokenizer()
    renderer = renderers.get_renderer("role_colon", tokenizer)
    source_sampler = args.checkpoint_path.replace("/weights/", "/sampler_weights/")
    reference = await service.create_sampling_client(model_path=source_sampler)
    sampling_params = types.SamplingParams(max_tokens=args.max_tokens, temperature=1.0, top_p=1.0, stop=renderer.get_stop_sequences())
    greedy_params = types.SamplingParams(max_tokens=args.max_tokens, temperature=0.0, top_p=1.0, stop=renderer.get_stop_sequences())

    def prompt_for(row):
        content = row['question'] + "\n\nSolve the problem with concise reasoning. End with the final answer on its own line: ANSWER: <answer>"
        return renderer.build_generation_prompt([renderers.Message(role="user", content=content)])

    def text_for(seq):
        return renderers.get_text_content(renderer.parse_response(seq.tokens)[0])

    def require_budget(prospective):
        if not within_budget(rates, tracker.cumulative, prospective, args.train_budget) or args.prior_cost_usd+rates.estimate_usd(tracker.cumulative+prospective)>args.total_budget:
            raise RuntimeError("Training budget limit reached before submitting next batch")

    async def reward_for(text, gold):
        if args.reward_mode=='course':
            from grpo_rewards import course_correctness
            return await course_correctness(text,gold)
        return correctness(text,gold)

    async def dev_eval(sampler, label):
        prompts = [prompt_for(row) for row in dev]
        require_budget(TokenUsage(prefill_uncached=sum(p.length for p in prompts), sampled=len(prompts)*args.max_tokens))
        scores = []
        predictions=[]
        for start in range(0, len(dev), args.dev_concurrency):
            batch = await asyncio.gather(*[sampler.sample(prompt=p, num_samples=1, sampling_params=greedy_params) for p in prompts[start:start+args.dev_concurrency]])
            for i, response in enumerate(batch, start=start):
                tracker.record_step(usage_for_response(response, prompts[i].length, 1))
                text=text_for(response.sequences[0])
                score=await reward_for(text,dev[i]['answer'])
                scores.append(score)
                predictions.append({'id':dev[i]['id'],'gold':dev[i]['answer'],'response':text,'reward':score,'generated_tokens':len(response.sequences[0].tokens)})
        write_json(out/f'dev_predictions_{label}.json',predictions)
        result = {"label": label, "correct": int(sum(scores)), "count": len(scores), "accuracy": float(np.mean(scores)), "estimated_usd": rates.estimate_usd(tracker.cumulative)}
        with (out / "dev_history.jsonl").open("a") as f:
            f.write(json.dumps(result)+"\n")
        LOG.info("Development %s", result)
        return result['accuracy']

    update(phase="baseline_dev")
    baseline_dev = await dev_eval(reference, "sft_step1250")
    if args.comparison_sampler:
        comparison_sampler=await service.create_sampling_client(model_path=args.comparison_sampler)
        await dev_eval(comparison_sampler,'previous_grpo')
    checkpoints = []
    best = None
    optimizer_steps = 0
    executed = 0
    total_groups = 0
    total_mixed = 0
    last_checkpoint_step = -1
    last_checkpoint_optimizer_steps = -1
    stop_reason = "requested_steps_completed"
    dev_bound = TokenUsage(prefill_uncached=sum(prompt_for(r).length for r in dev), sampled=len(dev)*args.max_tokens)

    async def checkpoint(step, sampler):
        nonlocal best, last_checkpoint_step, last_checkpoint_optimizer_steps
        name = f"{args.run_name}_step_{step}"
        state = await tc.save_state(name=name)
        weights = await tc.save_weights_for_sampler(name=name)
        score = await dev_eval(sampler, f"grpo_step_{step}")
        item = {"iteration": step, "optimizer_steps": optimizer_steps, "training_state_path": state.path, "checkpoint_path": weights.path, "base_model": MODEL, "renderer_name": "role_colon", "dev_accuracy": score, "published": False, "estimated_training_usd": rates.estimate_usd(tracker.cumulative)}
        checkpoints.append(item)
        write_json(out / "checkpoints.json", checkpoints)
        if best is None or score > best['dev_accuracy']:
            best = item
            write_json(out / "best_checkpoint.json", item)
        last_checkpoint_step = step
        last_checkpoint_optimizer_steps = optimizer_steps

    try:
        update(phase="training", baseline_dev_accuracy=baseline_dev)
        sampler = await tc.save_weights_and_get_sampling_client()
        for step in range(1, args.steps + 1):
            if hard_train:
                n_hard=args.groups_per_batch//2
                rows=rng.sample(train,args.groups_per_batch-n_hard)+rng.sample(hard_train,n_hard)
                rng.shuffle(rows)
            else:
                rows = rng.sample(train, min(args.groups_per_batch, len(train)))
            prompts = [prompt_for(row) for row in rows]
            G = args.group_size
            max_full = G*sum(p.length+args.max_tokens for p in prompts)
            prospective = TokenUsage(sampled=G*len(rows)*args.max_tokens + (G*len(rows) if args.kl_coef else 0), prefill_uncached=G*sum(p.length for p in prompts) + (max_full if args.kl_coef else 0), trained=max_full*args.ppo_epochs)
            if not within_budget(rates,tracker.cumulative,prospective+dev_bound,args.train_budget) or args.prior_cost_usd+rates.estimate_usd(tracker.cumulative+prospective+dev_bound)>args.total_budget:
                stop_reason = 'training_budget_reserved_for_checkpoint_and_evaluation'
                LOG.info('Stopping training before another batch would exceed the budget')
                break
            responses = await asyncio.gather(*[sampler.sample(prompt=p,num_samples=G,sampling_params=sampling_params).coroutine() for p in prompts],return_exceptions=True)
            datums, lengths, rewards_flat = [], [], []
            mixed = 0
            batch_usage = TokenUsage()
            with (out / "rollouts.jsonl").open("a") as f:
                failed_rollouts = []
                for row, prompt, response in zip(rows,prompts,responses,strict=True):
                    if isinstance(response,BaseException):
                        failed_rollouts.append(type(response).__name__)
                        continue
                    if len(response.sequences) != G:
                        raise ValueError("Incomplete rollout group")
                    batch_usage += usage_for_response(response, prompt.length, G)
                    texts = [text_for(s) for s in response.sequences]
                    rewards = [await reward_for(text,row['answer']) for text in texts]
                    advantages = normalized_advantages(rewards)
                    rewards_flat.extend(rewards)
                    f.write(json.dumps({"iteration":step,"id":row['id'],"gold":row['answer'],"rewards":rewards,"responses":texts,"generated_lengths":[len(s.tokens) for s in response.sequences]},ensure_ascii=False)+"\n")
                    if not np.any(advantages):
                        continue
                    mixed += 1
                    pt = prompt.to_ints()
                    for seq, advantage in zip(response.sequences,advantages,strict=True):
                        datums.append(build_datum(pt,list(seq.tokens),seq.logprobs,float(advantage)))
                        lengths.append(len(seq.tokens))
            tracker.record_step(batch_usage)
            if failed_rollouts:
                raise RuntimeError(f'Incomplete rollout batch: {failed_rollouts}; successful responses were accounted for')
            total_groups += len(rows)
            total_mixed += mixed
            kl_metrics = {}
            if datums:
                if args.kl_coef:
                    kl_metrics, ref_usage = await incorporate_kl_penalty(datums, reference, args.kl_coef, 0.0)
                    tracker.record_step(ref_usage)
                for datum, length in zip(datums,lengths,strict=True):
                    datum.loss_fn_inputs.pop('mask')
                    adv = np.asarray(datum.loss_fn_inputs['advantages'].tolist(),dtype=np.float32)/length
                    if not np.isfinite(adv).all():
                        raise ValueError("Nonfinite token advantages")
                    datum.loss_fn_inputs['advantages'] = TensorData.from_numpy(adv)
                tokens = sum(d.model_input.length for d in datums)
                require_budget(TokenUsage(trained=tokens*args.ppo_epochs))
                loss_metrics = {}
                for epoch in range(args.ppo_epochs):
                    fb = await tc.forward_backward(datums,loss_fn="ppo",loss_fn_config={"clip_low_threshold":0.8,"clip_high_threshold":1.2})
                    action_diffs=[]
                    for datum,length,output in zip(datums,lengths,fb.loss_fn_outputs,strict=True):
                        current=np.asarray(output['logprobs'].tolist(),dtype=np.float64)[-length:]
                        old=np.asarray(datum.loss_fn_inputs['logprobs'].tolist(),dtype=np.float64)[-length:]
                        if not np.isfinite(current).all():raise ValueError('Nonfinite completion log probabilities')
                        action_diffs.extend((old-current).tolist())
                    await tc.optim_step(types.AdamParams(learning_rate=args.lr,beta1=0.9,beta2=0.95,eps=1e-8))
                    optimizer_steps += 1
                    tracker.record_step(TokenUsage(trained=tokens))
                    loss_metrics = dict(fb.metrics)
                    ratios=np.exp(-np.asarray(action_diffs))
                    loss_metrics.update(completion_only_kl_old_current=float(np.mean(action_diffs)),completion_only_ratio_mean=float(ratios.mean()),completion_only_clip_fraction=float(np.mean((ratios<0.8)|(ratios>1.2))))
                sampler = await tc.save_weights_and_get_sampling_client()
            else:
                loss_metrics = {}
            executed = step
            metrics = {"iteration":step,"optimizer_steps":optimizer_steps,"mean_reward":float(np.mean(rewards_flat)),"mixed_groups":mixed,"groups":len(rows),"estimated_usd":rates.estimate_usd(tracker.cumulative),"tokens":asdict(tracker.cumulative),"loss_metrics":loss_metrics,"kl_metrics":kl_metrics}
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(metrics,default=str)+"\n")
            LOG.info("GRPO %s",metrics)
            update(phase="training",**{k:v for k,v in metrics.items() if k not in ['loss_metrics','kl_metrics']})
            if optimizer_steps and (step==1 or step%args.save_every==0):
                await checkpoint(step,sampler)
        if not optimizer_steps:
            raise RuntimeError("All reward groups were constant; no optimizer step occurred")
        if last_checkpoint_step != executed:
            await checkpoint(executed,sampler)
    except Exception:
        if optimizer_steps and last_checkpoint_optimizer_steps != optimizer_steps:
            state = await tc.save_state(name=f"{args.run_name}_recovery_{optimizer_steps}")
            weights = await tc.save_weights_for_sampler(name=f"{args.run_name}_recovery_{optimizer_steps}")
            write_json(out / "recovery_checkpoint.json",{"training_state_path":state.path,"checkpoint_path":weights.path,"optimizer_steps":optimizer_steps})
        raise
    write_json(out / "training_summary.json", {"source_checkpoint":args.checkpoint_path,"baseline_dev_accuracy":baseline_dev,"best_checkpoint":best,"iterations":executed,"optimizer_steps":optimizer_steps,"mixed_groups":total_mixed,"total_groups":total_groups,"stop_reason":stop_reason,"estimated_usd":rates.estimate_usd(tracker.cumulative),"tokens":asdict(tracker.cumulative),"algorithm":"GRPO group population-std advantages + clipped PPO, sequence-mean reduction; frozen SFT KL reward shaping","kl_coef":args.kl_coef})
    update(phase="full_evaluation",checkpoint_path=best['checkpoint_path'],optimizer_steps=optimizer_steps)
    if not args.skip_full_eval:
        from evaluation.eval_all import run_core, MAX_TOKENS
        original_sample = tinker.SamplingClient.sample
        evaluation_reserved = 0.0
        evaluation_requests = 0
        cost_lock = threading.Lock()

        def budgeted_sample(self, prompt, num_samples, sampling_params, **kwargs):
            # Reserve each request's maximum cost, including retries performed
            # by Inspect (a new sample call). Do not refund shorter responses.
            nonlocal evaluation_reserved, evaluation_requests
            bound = rates.estimate_usd(TokenUsage(prefill_uncached=prompt.length*num_samples, sampled=sampling_params.max_tokens*num_samples))
            with cost_lock:
                if args.prior_cost_usd+rates.estimate_usd(tracker.cumulative)+evaluation_reserved+bound>args.total_budget:
                    raise RuntimeError('Total experiment budget guard stopped evaluation')
                evaluation_reserved += bound
                evaluation_requests += 1
                write_json(out/'evaluation_cost_bound.json',{'maximum_requested_usd':evaluation_reserved,'requests':evaluation_requests,'training_estimated_usd':rates.estimate_usd(tracker.cumulative),'previous_experiments_upper_estimate_usd':args.prior_cost_usd,'total_budget_usd':args.total_budget})
            return original_sample(self,prompt=prompt,num_samples=num_samples,sampling_params=sampling_params,**kwargs)

        tinker.SamplingClient.sample = budgeted_sample
        try:
            for label, path in [('sft_results',source_sampler),('grpo_results',best['checkpoint_path'])]:
                if label=='sft_results' and args.baseline_results:
                    cached_path=Path(args.baseline_results)
                    validate_baseline(cached_path,path)
                    shutil.copyfile(cached_path,out/f'{label}.json')
                    write_json(out/'baseline_reuse.json',{'source':str(cached_path),'sha256':hashlib.sha256(cached_path.read_bytes()).hexdigest(),'same_checkpoint_settings_and_evaluator_sources':True})
                    continue
                LOG.info('Full evaluation %s',label)
                _, task_results = await run_core(base_model=MODEL,checkpoint_path=path,renderer_name='role_colon',temperature=0.0,top_p=1.0,limit=None,log_dir=str(out/'eval_logs'/label),verbose=False)
                result={'checkpoint_path':path,'base_model':MODEL,'settings':{'renderer_name':'role_colon','temperature':0.0,'top_p':1.0,'max_tokens':MAX_TOKENS,'limit':None},**task_results}
                write_json(out/f'{label}.json',result)
                for task,n in [('ifeval',541),('math500',500),('mbpp',257)]:
                    if len(result.get(task,{}).get('samples',[]))!=n:
                        raise RuntimeError(f'{label}: incomplete {task} evaluation')
        finally:
            tinker.SamplingClient.sample = original_sample
    update(phase="complete",checkpoint_path=best['checkpoint_path'],estimated_training_usd=rates.estimate_usd(tracker.cumulative),optimizer_steps=optimizer_steps)


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-path',default=SOURCE)
    p.add_argument('--data-dir',default='data/grpo_math')
    p.add_argument('--include-hard-math',action='store_true',help='Mix GSM8K and decontaminated MATH train levels3-5 equally')
    p.add_argument('--output-dir',required=True)
    p.add_argument('--run-name',required=True)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--groups-per-batch',type=int,default=8)
    p.add_argument('--group-size',type=int,default=4)
    p.add_argument('--ppo-epochs',type=int,default=2)
    p.add_argument('--max-tokens',type=int,default=2048)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--kl-coef',type=float,default=0.01)
    p.add_argument('--dev-size',type=int,default=32)
    p.add_argument('--dev-concurrency',type=int,default=8)
    p.add_argument('--reward-mode',choices=['legacy','course'],default='legacy')
    p.add_argument('--comparison-sampler')
    p.add_argument('--baseline-results')
    p.add_argument('--save-every',type=int,default=10)
    p.add_argument('--train-budget',type=float,default=15.0,help='Estimated USD, reserving $10 of the $25 total for full evaluation')
    p.add_argument('--total-budget',type=float,default=25.0)
    p.add_argument('--prior-cost-usd',type=float,default=0.0)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--skip-full-eval',action='store_true')
    args=p.parse_args()
    for name in ['steps','groups_per_batch','group_size','ppo_epochs','max_tokens','dev_size','dev_concurrency','save_every']:
        if getattr(args,name)<=0:p.error(f'{name} must be positive')
    if args.group_size<2:p.error('group-size must be at least two')
    if not math.isfinite(args.lr) or args.lr<=0:p.error('lr must be finite and positive')
    if not math.isfinite(args.kl_coef) or args.kl_coef<0:p.error('kl-coef must be finite and nonnegative')
    if not (0<args.train_budget<=args.total_budget<=25):p.error('Require 0 < train-budget <= total-budget <= the approved $25 cap')
    if not math.isfinite(args.prior_cost_usd) or not 0<=args.prior_cost_usd<args.total_budget:p.error('prior-cost-usd must be nonnegative and less than the total budget')
    if not args.checkpoint_path.startswith('tinker://') or '/weights/' not in args.checkpoint_path:p.error('A training-state /weights/ checkpoint is required')
    return args


if __name__=='__main__':
    args=parse_args()
    try:
        asyncio.run(main(args))
    except Exception as exc:
        message=str(exc)
        key=os.environ.get('TINKER_API_KEY')
        if key:message=message.replace(key,'[REDACTED]')
        path=Path(args.output_dir)
        if path.exists():
            write_json(path/'error.json',{'type':type(exc).__name__,'message':message})
            previous=json.loads((path/'status.json').read_text()) if (path/'status.json').exists() else {}
            write_json(path/'status.json',{**previous,'phase':'failed','error_type':type(exc).__name__})
        LOG.exception('GRPO job failed')
        sys.exit(1)
