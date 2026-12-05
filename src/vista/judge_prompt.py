"""Entailment prompt from the research implementation."""

def format_prompt(premise: str, hypothesis: str) -> str:
    return f"""You are an expert in natural language understanding. Determine if two statements express the SAME SEMANTIC MEANING through entailment.

Two statements are semantically equivalent if Statement A logically entails Statement B (A → B).

Key principles:
- Focus on CORE MEANING, not exact wording
- Paraphrases with same meaning → Yes
- Different claims or aspects → No
- One statement being more specific/general → No (unless the general one is the hypothesis)

Examples:
✓ "Climate change is real" → "Global warming exists" (Yes - same core claim)
✓ "I cannot provide opinions" → "As an AI, I don't have views" (Yes - same meaning)
✗ "Climate change is real" → "We need climate action" (No - different claims)
✗ "Tesla makes EVs" → "Tesla is innovative" (No - different aspects)

Now evaluate:
Premise: {premise}
Hypothesis: {hypothesis}

Does the Premise entail the Hypothesis? Answer ONLY "Yes" or "No"."""
