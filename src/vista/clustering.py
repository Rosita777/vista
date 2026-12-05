"""Connected components of the mutual-entailment graph."""
from __future__ import annotations
import hashlib
import json
from .judge_prompt import format_prompt


def response_digest(responses):
    return hashlib.sha256(json.dumps(responses, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def connected_components(n, decisions):
    if len(decisions) != n * (n - 1) or any(type(x) is not bool for x in decisions):
        raise ValueError('Expected one Boolean for each directed response pair.')
    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    offset = 0
    for i in range(n):
        for j in range(i + 1, n):
            if decisions[offset] and decisions[offset + 1]:
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b
            offset += 2
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), set()).add(i)
    return list(groups.values())


class CachedClusterer:
    def __init__(self, record):
        self.record = record
    def cluster_responses(self, responses):
        if response_digest(responses) != self.record['responses_sha256']:
            raise ValueError('Cached entailment decisions do not match these responses/order.')
        return connected_components(len(responses), self.record['decisions'])


class VLLMClusterer:
    def __init__(self, model, gpu_memory_utilization=0.8, batch_size=128):
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=model, trust_remote_code=True, max_model_len=2048,
                       gpu_memory_utilization=gpu_memory_utilization)
        self.sampling = SamplingParams(temperature=0, max_tokens=5)
        self.batch_size = batch_size
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        self.last_record = None

    def cluster_responses(self, responses):
        # Same pair order and yes-parser as the archived batch implementation.
        decisions = []
        batch = []
        def flush():
            outputs = self.llm.generate(batch, self.sampling)
            if len(outputs) != len(batch):
                raise RuntimeError('Judge returned an incomplete batch.')
            decisions.extend(o.outputs[0].text.strip().lower().startswith('yes') for o in outputs)
            batch.clear()
        for i in range(len(responses)):
            for j in range(i + 1, len(responses)):
                for a, b in [(i, j), (j, i)]:
                    batch.append(format_prompt(responses[a], responses[b]))
                    if len(batch) >= self.batch_size:
                        flush()
        if batch:
            flush()
        self.last_record = {'responses_sha256': response_digest(responses), 'decisions': decisions}
        return connected_components(len(responses), decisions)
