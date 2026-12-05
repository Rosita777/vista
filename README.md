# VISTA — AAAI 2027

**VISTA: Auditing Semantic Divergence in Vision-Language Models**
Accepted at AAAI 2027 (Main Technical Track). [Paper](https://arxiv.org/abs/2607.02995) · [Extended paper](https://github.com/Rosita777/aaai2027-appendices/blob/main/vista-extended.pdf)

VISTA groups sampled answers by mutual entailment and scores how consistently
each model answers relative to its peers. High scores identify cases for human review.

This release contains the core method and one local sampling example.
Bring your own images, prompts and model responses. The paper's dataset,
model weights and API outputs are not included.

## Run Qwen2-VL on your own image

Use Linux with an NVIDIA GPU and a clean Python 3.10 environment.
From the repository root, replace the image path and prompt below.

```bash
python -m pip install -r requirements-gpu.txt
python -m pip install -e .
python -m vista collect \
  --image /path/to/image.jpg --prompt "Describe this image." \
  --samples 10 --output outputs/qwen2-vl.jsonl
```

The first run downloads Qwen2-VL-7B-Instruct unless you pass a local checkpoint
with `--model`. For a batch, replace `--image` and `--prompt` with
`--queries path/to/queries.jsonl`. Each line needs a unique string `query_id`,
an `image` path relative to the file, and a `prompt`.

## Score responses across models

The example above produces samples for one model. VISTA needs at least two
distinct models to measure disagreement. Use the same queries and sample count
for each model. For hosted models such as GPT-4o-mini, collect responses
separately using your own API access.

Supply one JSONL record per query and model. Keep `query_id`, `image_id`,
`prompt`, `topic` and `query_fingerprint` identical across peers. Set `model`
to a unique label and `responses` to a list of sampled strings. The collector
output shows the format.

```bash
python -m vista audit \
  --responses outputs/qwen2-vl.jsonl outputs/peer.jsonl \
  --models qwen2-vl,peer --samples 10 --judge vllm \
  --threshold 0.6 --output-dir outputs/audit
```

The audit uses Qwen3-4B-Instruct-2507 for entailment judgments by default.
Inspect `ranked.csv` for candidates and `scores.json` for the underlying scores.
Choose a new output path for each run.
