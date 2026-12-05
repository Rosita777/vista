"""Strict, model-name-independent input loading."""
from __future__ import annotations
import json
from pathlib import Path


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as handle:
        for index, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{path}:{index}: malformed JSON') from exc


def load_responses(paths, models, samples):
    if len(models) < 2 or len(set(models)) != len(models):
        raise ValueError('Specify at least two distinct model names.')
    if samples < 2:
        raise ValueError('At least two samples per model/query are required.')
    grouped, metadata = {}, {}
    for path in paths:
        for row in read_jsonl(path):
            q, m, responses = row['query_id'], row['model'], row['responses']
            if not isinstance(q, str) or not q:
                raise ValueError('query_id must be a nonempty string.')
            if m not in models:
                raise ValueError(f'Unexpected model {m}; use only the requested panel files.')
            if not isinstance(responses, list) or len(responses) != samples or any(not isinstance(x, str) for x in responses):
                raise ValueError(f'{q}/{m}: expected {samples} string responses.')
            group = grouped.setdefault(q, {})
            if m in group:
                raise ValueError(f'Duplicate query/model: {q}/{m}')
            group[m] = responses
            identity = {k: row.get(k) for k in ['topic', 'prompt', 'image_id', 'query_fingerprint']}
            if q in metadata and metadata[q] != identity:
                raise ValueError(f'{q}: inconsistent query metadata across models.')
            metadata[q] = identity
    if not grouped:
        raise ValueError('No response records found.')
    for q, group in grouped.items():
        if set(group) != set(models):
            raise ValueError(f'{q}: missing peer models {sorted(set(models) - set(group))}')
    return grouped, metadata


def load_queries(path):
    path = Path(path).resolve()
    rows = list(read_jsonl(path))
    if not rows or len({r['query_id'] for r in rows}) != len(rows):
        raise ValueError('Query manifest is empty or has duplicate IDs.')
    for row in rows:
        if not isinstance(row['prompt'], str) or not row['prompt'].strip():
            raise ValueError('Each query requires a nonempty prompt.')
        image = Path(row['image'])
        if not image.is_absolute():
            image = path.parent / image
        if not image.is_file():
            raise FileNotFoundError(image)
        row = dict(row)
        row['image'] = str(image)
        yield row
