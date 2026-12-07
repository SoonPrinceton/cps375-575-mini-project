"""Expand the train-derived development set without changing RL training data.

The first experiment's training files are copied byte-for-byte. Development
keeps its original 32 GSM8K and 32 MATH questions and adds held-out, audited
training-split questions from the exact same pinned dataset revisions.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil

from prepare_grpo_data import BenchmarkBlocklist, audit_rows, prompt_hash, write_json, write_pool


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=Path('data/grpo_math'))
    parser.add_argument('--output-dir', type=Path, default=Path('data/grpo_math_round2'))
    parser.add_argument('--cache-dir', type=Path, default=Path('data/.cache/huggingface'))
    parser.add_argument('--dev-per-source', type=int, default=100)
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--allow-network', action='store_true', help='Permit downloads when pinned data is not cached')
    args = parser.parse_args()
    if args.source_dir.resolve() == args.output_dir.resolve():
        parser.error('Use a new directory; the original experiment must remain unchanged')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Output directory is not empty; choose a new destination')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ['HF_HOME'] = str(args.cache_dir.resolve())
    if not args.allow_network:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['HF_DATASETS_OFFLINE'] = '1'
    from datasets import DownloadConfig, load_dataset
    from tinker_cookbook.recipes.math_rl.math_grading import extract_boxed

    original = json.loads((args.source_dir / 'manifest.json').read_text())
    source_metadata = {entry['dataset']: entry for entry in original['optimization_sources']}
    all_old = {name: read_rows(args.source_dir / filename) for name, filename in [
        ('train', 'train.jsonl'), ('math_train', 'math_train.jsonl'),
        ('dev', 'dev.jsonl'), ('math_dev', 'math_dev.jsonl'),
    ]}
    original_rows = [row for rows in all_old.values() for row in rows]
    reserved_ids = {row['id'] for row in original_rows}
    reserved_prompts = {prompt_hash(row['question']) for row in original_rows}
    download = DownloadConfig(local_files_only=not args.allow_network)

    def load_pinned(metadata):
        dataset = load_dataset(
            metadata['dataset'], name=metadata['config'], split=metadata['split'],
            revision=metadata['revision'], cache_dir=str(args.cache_dir / 'datasets'),
            token=False, download_config=download,
        )
        if metadata.get('fingerprint') and dataset._fingerprint != metadata['fingerprint']:
            raise ValueError(f"Pinned cache fingerprint mismatch for {metadata['dataset']}/{metadata['config']}")
        return dataset

    benchmark_metadata = original['benchmark_sources_for_dedup_only']
    # Cached Arrow reads themselves use threads; nesting concurrent loads can
    # race in tqdm's global lock setup, so these small reads are sequential.
    benchmarks = [load_pinned(metadata) for metadata in benchmark_metadata]
    threshold = original['audit']['near_duplicate_threshold']
    blocklist = BenchmarkBlocklist([
        (metadata['dataset'], dataset, metadata['question_field'])
        for metadata, dataset in zip(benchmark_metadata, benchmarks, strict=True)
    ], threshold)

    gsm_metadata = source_metadata['openai/gsm8k']
    gsm_source = load_pinned(gsm_metadata)
    gsm_candidates = []
    for i, row in enumerate(gsm_source):
        answer = row['answer'].rsplit('####', 1)[-1].strip().replace(',', '')
        if '####' not in row['answer'] or not re.fullmatch(r'[-+]?(?:\d+(?:\.\d+)?|\.\d+)', answer):
            continue
        gsm_candidates.append({
            'id': f'gsm8k:train:{i}', 'question': row['question'].strip(), 'answer': answer,
            'source': 'openai/gsm8k', 'config': 'main', 'split': 'train', 'source_index': i,
        })

    math_metadata = source_metadata['EleutherAI/hendrycks_math']
    math_candidates = []
    math_fingerprints = {}
    for config in math_metadata['configs']:
        dataset = load_pinned({**math_metadata, 'config': config,
                               'fingerprint': math_metadata['fingerprints'][config]})
        math_fingerprints[config] = dataset._fingerprint
        for i, row in enumerate(dataset):
            level = str(row.get('level', ''))
            if not re.search(r'\b[345]\b', level):
                continue
            try:
                answer = extract_boxed(row['solution'])
            except Exception:
                continue
            math_candidates.append({
                'id': f'hendrycks_math:{config}:train:{i}', 'question': row['problem'].strip(),
                'answer': answer, 'source': 'EleutherAI/hendrycks_math', 'config': config,
                'split': 'train', 'source_index': i, 'level': level,
            })

    additions, audits = {}, {}
    for offset, (name, candidates) in enumerate([('dev', gsm_candidates), ('math_dev', math_candidates)]):
        clean, exclusions = audit_rows(candidates, blocklist)
        eligible = [row for row in clean if row['id'] not in reserved_ids
                    and row['prompt_sha256'] not in reserved_prompts]
        random.Random(args.seed + offset).shuffle(eligible)
        needed = args.dev_per_source - len(all_old[name])
        if needed < 0 or len(eligible) < needed:
            raise ValueError(f'{name}: insufficient eligible rows for requested development size')
        chosen = eligible[:needed]
        additions[name] = chosen
        reserved_ids.update(row['id'] for row in chosen)
        reserved_prompts.update(row['prompt_sha256'] for row in chosen)
        audits[name] = {
            'candidate_count': len(candidates), 'eligible_after_benchmark_audit': len(clean),
            'eligible_outside_all_original_pools': len(eligible), 'exclusions': exclusions,
            'added_count': len(chosen), 'added_ids': [row['id'] for row in chosen],
            'added_prompt_sha256': [row['prompt_sha256'] for row in chosen],
        }

    expanded_dev = all_old['dev'] + additions['dev']
    expanded_math_dev = all_old['math_dev'] + additions['math_dev']
    training_rows = all_old['train'] + all_old['math_train']
    development_rows = expanded_dev + expanded_math_dev
    assert all(row['split'] == 'train' for row in training_rows + development_rows)
    train_ids = {row['id'] for row in training_rows}
    dev_ids = {row['id'] for row in development_rows}
    train_hashes = {prompt_hash(row['question']) for row in training_rows}
    dev_hashes = {prompt_hash(row['question']) for row in development_rows}
    assert len(train_ids) == len(training_rows) == len(train_hashes)
    assert len(dev_ids) == len(development_rows) == len(dev_hashes)
    assert not train_ids & dev_ids and not train_hashes & dev_hashes
    assert all(blocklist.match(row['question']) is None for row in development_rows)

    manifest = json.loads(json.dumps(original))
    copied_hashes = {}
    for name, filename in [('train', 'train.jsonl'), ('math_train', 'math_train.jsonl'), ('pilot', 'pilot.jsonl')]:
        source, target = args.source_dir / filename, args.output_dir / filename
        shutil.copyfile(source, target)
        assert sha256(source) == sha256(target) == original['pools'][name]['sha256']
        copied_hashes[name] = sha256(target)
        manifest['pools'][name] = {**original['pools'][name], 'path': str(target)}
    manifest['pools']['dev'] = write_pool(args.output_dir / 'dev.jsonl', expanded_dev)
    manifest['pools']['math_dev'] = write_pool(args.output_dir / 'math_dev.jsonl', expanded_math_dev)
    manifest['round2'] = {
        'source_manifest': str(args.source_dir / 'manifest.json'),
        'source_manifest_sha256': sha256(args.source_dir / 'manifest.json'),
        'preparation_script_sha256': sha256(Path(__file__)),
        'seed': args.seed, 'dev_per_source': args.dev_per_source,
        'original_dev_retained_per_source': {name: len(all_old[name]) for name in additions},
        'training_files_copied_byte_for_byte': copied_hashes,
        'train_ids': sorted(train_ids), 'dev_ids': sorted(dev_ids),
        'train_dev_id_intersection': 0, 'train_dev_prompt_intersection': 0,
        'gsm_fingerprint': gsm_source._fingerprint, 'math_fingerprints': math_fingerprints,
        'benchmark_questions_used_for_optimization_or_development': 0,
        'addition_audits': audits,
        'note': 'All added development rows come only from pinned train splits; public benchmarks serve only as the deduplication blocklist.',
    }
    write_json(args.output_dir / 'manifest.json', manifest)
    print(json.dumps({
        'train_counts': {'gsm': len(all_old['train']), 'math': len(all_old['math_train'])},
        'dev_counts': {'gsm': len(expanded_dev), 'math': len(expanded_math_dev)},
        'copied_training_sha256': copied_hashes,
        'added_dev': {name: len(rows) for name, rows in additions.items()},
        'manifest': str(args.output_dir / 'manifest.json'),
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
