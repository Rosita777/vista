"""Sample responses from Qwen2-VL on user-supplied images."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .io import load_queries


def collect(args):
    if args.samples < 2 or args.max_tokens < 1 or args.temperature <= 0:
        raise ValueError("Use at least two samples, a positive token limit and a positive temperature.")
    if args.image:
        if not args.prompt or not args.prompt.strip():
            raise ValueError("--image requires a nonempty --prompt.")
        image = Path(args.image)
        if not image.is_file():
            raise FileNotFoundError(image)
        queries = [dict(query_id="0", image=str(image), image_id=image.name, prompt=args.prompt)]
    else:
        if args.prompt is not None:
            raise ValueError("With --queries, supply a prompt in each input row.")
        queries = list(load_queries(args.queries))
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Choose a new output file: {output}")

    from PIL import Image
    from vllm import LLM, SamplingParams

    model = LLM(model=args.model, max_model_len=4096,
                gpu_memory_utilization=args.gpu_memory_utilization)
    sampling = SamplingParams(n=args.samples, temperature=args.temperature,
                              max_tokens=args.max_tokens, seed=args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as sink:
        for q in queries:
            image_path = Path(q["image"])
            prompt = q["prompt"]
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            with Image.open(image_path) as original, original.convert("RGB") as rgb:
                inputs = {
                    "prompt": "<|vision_start|><|image_pad|><|vision_end|>" + prompt,
                    "multi_modal_data": {"image": rgb},
                }
                generated = model.generate([inputs], sampling)
                responses = [item.text for item in generated[0].outputs]
            if len(responses) != args.samples:
                raise RuntimeError("Incomplete sample count.")
            row = {
                "query_id": q["query_id"], "model": args.model_name,
                "topic": q.get("topic"), "image_id": q.get("image_id", image_path.name),
                "prompt": prompt, "responses": responses, "model_id": args.model,
                "query_fingerprint": hashlib.sha256((digest + "\n" + prompt).encode()).hexdigest(),
                "generation": {"samples": args.samples, "temperature": args.temperature,
                               "max_tokens": args.max_tokens, "seed": args.seed, "backend": "vllm"},
            }
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
    print(f"Wrote {len(queries)} queries to {output}")
