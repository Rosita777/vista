"""Command line interface for the VISTA main audit."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from .io import load_responses
from .clustering import CachedClusterer, VLLMClusterer
from .metrics import process_single_task


def audit(args):
    if not 0 <= args.threshold <= 1:
        raise ValueError('threshold must lie in [0, 1]')
    models = args.models.split(',')
    grouped, metadata = load_responses(args.responses, models, args.samples)
    destination = Path(args.output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Output directory must be new or empty.')
    if args.judge == 'cached':
        if not args.decisions:
            raise ValueError('--decisions is required for cached judging.')
        cached = json.loads(Path(args.decisions).read_text())
        if set(cached) != set(grouped):
            raise ValueError('Cached query IDs must exactly match the response queries.')
    else:
        judge = VLLMClusterer(args.judge_model, args.gpu_memory_utilization, args.batch_size)
    destination.mkdir(parents=True, exist_ok=True)
    results, rows, cache_out = [], [], {}
    for i, q in enumerate(sorted(grouped)):
        clusterer = CachedClusterer(cached[q]) if args.judge == 'cached' else judge
        # The retained research function sorts model names before pooling responses.
        result = process_single_task(i, metadata[q].get('topic') or '', 0, 0, grouped[q], clusterer)
        result['query_id'] = q
        result['query_metadata'] = metadata[q]
        results.append(result)
        for model, scores in result['model_metrics'].items():
            rows.append({'query_id': q, 'model': model, 'topic': metadata[q].get('topic') or '',
                         'semantic_entropy': scores['semantic_entropy'], 'confidence': scores['confidence'],
                         'divergence': scores['divergence'], 'suspicion_score': scores['suspicion_score'],
                         'flagged': scores['suspicion_score'] >= args.threshold})
        cache_out[q] = cached[q] if args.judge == 'cached' else judge.last_record
    rows.sort(key=lambda x: (-x['suspicion_score'], x['query_id'], x['model']))
    (destination/'scores.json').write_text(json.dumps(results, ensure_ascii=False, indent=2)+'\n')
    (destination/'entailment_cache.json').write_text(json.dumps(cache_out, ensure_ascii=False)+'\n')
    with (destination/'ranked.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {'queries':len(grouped),'models':models,'samples_per_model_query':args.samples,
               'model_query_evaluations':len(rows),'threshold':args.threshold,
               'flagged':sum(x['flagged'] for x in rows),'judge':args.judge,
               'judge_model':args.judge_model if args.judge=='vllm' else None,
               'flags_are':'peer-relative divergence candidates for human review'}
    (destination/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('audit', help='Pool, cluster, score, and rank sampled model responses.')
    p.add_argument('--responses', nargs='+', required=True)
    p.add_argument('--models', required=True, help='Exact comma-separated peer panel.')
    p.add_argument('--samples', type=int, default=10)
    p.add_argument('--threshold', type=float, default=0.6)
    p.add_argument('--judge', choices=['cached','vllm'], required=True)
    p.add_argument('--decisions', help='Cached directed entailment decisions, keyed by query ID.')
    p.add_argument('--judge-model', default='Qwen/Qwen3-4B-Instruct-2507')
    p.add_argument('--gpu-memory-utilization', type=float, default=0.8)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--output-dir', required=True)
    p.set_defaults(func=audit)
    p = sub.add_parser('collect', help='Sample responses with Qwen2-VL.')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', help='Path to your image.')
    source.add_argument('--queries', help='JSONL with query_id, image and prompt per row.')
    p.add_argument('--prompt', help='Question for --image.')
    p.add_argument('--model', default='Qwen/Qwen2-VL-7B-Instruct', help='Qwen2-VL checkpoint or local directory.')
    p.add_argument('--model-name', default='qwen2-vl', help='Unique model label for the audit.')
    p.add_argument('--samples', type=int, default=10)
    p.add_argument('--temperature', type=float, default=0.7)
    p.add_argument('--max-tokens', type=int, default=512)
    p.add_argument('--seed', type=int, default=13)
    p.add_argument('--gpu-memory-utilization', type=float, default=0.8)
    p.add_argument('--output', required=True)
    from .collect import collect
    p.set_defaults(func=collect)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
