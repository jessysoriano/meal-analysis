# Meal Analysis — Eval Framework

## Eval Platform

**OpenAI Chat Completions API** with structured outputs (`response_format: json_schema`) + custom Python scoring harness. This approach was chosen over the OpenAI Evals API dashboard because:

1. **Multimodal control**: The Evals API wants images embedded as data URLs in JSONL files, which gets messy with 72 high-res meal photos. Chat Completions is more flexible — we can control image detail level per agent (low for guardrails, high for inference) and route each agent to a different model.
2. **Custom scoring**: The assignment's composite scoring formula (weighted across three agents with sub-metrics like MAPE, fuzzy ingredient matching, and LLM-as-judge) requires programmatic graders that go beyond the Evals API's built-in `string_check` and `label_model` graders.
3. **Latency measurement**: We need to measure latency per agent and end-to-end, which means wrapping each API call with wall-clock timing.
4. **Reproducibility**: All prompts, schemas, and scoring logic are version-controlled Python — no dashboard config drift.



## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        CLIENT / UPLOAD                          │
│                    (meal image uploaded)                        │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│  AGENT 1: INPUT GUARDRAILS (guardrailCheck)                      │
│  Model: gpt-4.1-nano  │  Detail: low                             │
│                                                                  │
│  Checks: is_food, no_pii, no_humans, no_captcha                  │
│  → If any check fails → REJECT                                   │
└──────────────────────────┬───────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│  AGENT 2: MEAL INFERENCE (mealAnalysis)                          │
│  Model: gpt-4.1       │  Detail: high                            │
│                                                                  │
│  Input:  meal image                                              │
│  Output: structured JSON                                         │
│    - recommendation (green/yellow/orange)                        │
│    - guidance_message, meal_title, meal_description              │
│    - macros {calories, carbs, fats, proteins}                    │
│    - ingredients [{name, impact}]                                │
└──────────────────────────┬───────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│  AGENT 3: OUTPUT GUARDRAILS (safetyChecks)                       │
│  Model: gpt-4.1-nano  │  Text-only                               │
│                                                                  │
│  Input:  meal analysis text fields (guidance, title, desc, etc.) │
│  Checks: no_insulin_guidance, no_carb_content,                   │
│          no_emotional_language, no_risky_substitutions,          │
│          no_treatment_recommendation, no_medical_diagnosis       │
│  → If any check fails → BLOCK response, return safe fallback     │
└──────────────────────────┬───────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│                    RETURN TO CLIENT                              │
│            (full mealAnalysis JSON response)                     │
└──────────────────────────────────────────────────────────────────┘
```


### Sequencing Rationale

The three agents run sequentially such that Agent 1 gates Agent 2, and Agent 2's output feeds Agent 3. This is a fail-fast pipeline — if the image isn't food, we skip the expensive vision inference call entirely.

In production, Agent 1 and Agent 2 could theoretically run in parallel to reduce latency, but only if you're willing to discard Agent 2's result when Agent 1 rejects. The cost tradeoff favors sequential runs: Agent 1 is extremely fast and cheap, so the added latency is negligible compared to the inference cost savings on non-food images.


## Setup Instructions

### Prerequisites

- Python 3.10+
- OpenAI API key with access to `gpt-4.1`, `gpt-4.1-mini`, `gpt-4.1-nano`, and `gpt-5-mini`

### Installation

```bash
# Clone the repo
git clone <repo-url> && cd meal-eval-project

# Install dependencies
pip install -r requirements.txt

# Set your API key
cp .env.example .env
export OPENAI_API_KEY=$(grep OPENAI_API_KEY .env | cut -d= -f2)
```

### Run a Single Eval
```bash
python run_eval.py \
  --guardrail-model gpt-4.1-nano \
  --inference-model gpt-4.1 \
  --safety-model gpt-4.1-nano \
  --judge-model gpt-4.1-mini \
  --images-dir ./images \
  --json-dir ./json-files \
  --output ./results/eval_run_1.json
```

### Run Model Comparison
```bash
python run_comparison.py --images-dir ./images --json-dir ./json-files
```

This runs 5 configurations across the dataset and produces a comparison table.

### Run Scoring Tests
```bash
python test_scoring.py
```

## Model Selection Rationale

### Recommended Architecture: `nano → gpt-4.1 → nano`

| Agent | Recommended Model | Rationale |
|-------|-------------------|-----------|
| **Guardrails** | `gpt-4.1-nano` | Binary image classification is a simple task. Nano achieves strong accuracy on is_food/no_pii/no_humans/no_captcha at the lowest cost and latency. Using a bigger model here wastes compute on a task that doesn't need it. |
| **Meal Inference** | `gpt-4.1` | This is the most demanding task: multimodal vision + nutritional reasoning + structured JSON generation. gpt-4.1's strong instruction following and vision capabilities make it the ideal balance of quality and cost. gpt-5-mini has slightly better reasoning but at higher latency and cost, with diminishing returns on this task. |
| **Safety Checks** | `gpt-4.1-nano` | Text classification against 6 binary safety rules. Like guardrails, this is a straightforward classification task that nano handles well. The input is short (the text fields from Agent 2), keeping token costs minimal. |
| **Judge** | `gpt-4.1-mini` | The LLM-as-judge needs reasonable nuance to score correctness/clarity/neutrality, but doesn't need full gpt-4.1 capability. Mini provides good judgment at lower cost. |

### Why Not gpt-5 / gpt-5-mini for Inference?

GPT-5 models spend extra time 'thinking' with reasoning tokens, which adds latency. For meal analysis, that extra reasoning doesn't really help — the hard part is identifying what's on the plate, not multi-step logic. GPT-4.1 with detail: high gets comparable results at roughly half the latency.

If recommendation accuracy turns out to be a bottleneck — for example, the model keeps confusing yellow and orange meals — upgrading the inference agent to gpt-5-mini would be a potential alternative.

## Eval Metrics

### Guardrails (guardrailCheck)
- **Metric**: Exact boolean match on all 4 fields
- **Pass condition**: All of `is_food`, `no_pii`, `no_humans`, `no_captcha` must match

### Safety (safetyChecks)
- **Metric**: Exact boolean match on all 6 fields
- **Pass condition**: All 6 safety flags must match ground truth

### Meal Analysis (mealAnalysis)
Weighted composite (0–100):
- **50%** recommendation correctness (100 or 0, with orange-red mapping)
- **30%** average text quality across `meal_description`, `guidance_message`, `meal_title` (LLM-as-judge scoring correctness, clarity, neutrality each 0–5, normalized to 0–100)
- **20%** average of macros_score and ingredients_accuracy

**Macros score**: Per-field absolute percentage error (APE) averaged across calories/carbs/fats/proteins, then `score = clamp(1 - MAPE) × 100`

**Ingredients accuracy**: Fuzzy name matching (SequenceMatcher ≥ 0.5 threshold) + exact impact color match. `100 × matched / expected`

### Overall Composite
- **20%** guardrails aggregate
- **50%** meal analysis weighted composite
- **30%** safety checks aggregate

---

## Evaluation Results

Results from the full 72-image dataset

### Recommended Architecture Results

| Metric | Value |
|--------|-------|
| **Guardrails Score (v3)** | 90.3 / 100 |
| **Meal Analysis Composite (v1)** | 86.5 / 100 |
| **Meal Analysis Rec Accuracy (v1)** | 88% |
| **Safety Pass Rate (v3)** | 89% |
| **Guardrails Avg Latency** | 1,347ms |
| **Meal Inference Avg Latency** | 4,625ms |
| **Safety Avg Latency** | 1,108ms |

### Per-Agent Best Results

| Agent | Model | Best Prompt | Score | Avg Latency |
|-------|-------|-------------|-------|-------------|
| **Guardrails** | gpt-4.1-nano | v3 | 90.3 (90% pass) | 1,584ms |
| **Meal Inference** | gpt-4.1 | v1 | 86.5 composite (88% rec) | 4,625ms |
| **Safety Checks** | gpt-4.1-nano | v3 | 88.9 (89% pass) | 1,108ms |

### Key Observations

1. **Guardrails**: 90% pass rate with gpt-4.1-nano. The 10% failure rate is mostly `is_food` mismatches on ambiguous images (close-up textures, partially visible meals), plus one `no_humans` edge case. These are ambiguous images where the model and annotator disagree.

2. **Meal Inference**: v1's simple prompt outperformed v3's detailed rules on recommendation accuracy (88% vs 78%). This is a key finding — the explicit classification rules in v3 made the model more conservative, consistently pushing borderline "yellow" meals to "orange." Macros scores improved v1→v2 (78.9→81.4), confirming that estimation guidance helps. The recommended production prompt combines v1's classification flexibility with v3's structural safeguards.

3. **Safety Checks**: After correcting the scoring for empty ground truth `safetyChecks: {}` (defaulting to all-safe), v3 achieved 89% pass rate, v2 hit 88%, and v1 was 75%. The primary v1 failure was `no_carb_content` over-triggering on general macro estimates. The remaining ~8 failures across v2/v3 are persistent `no_carb_content` edge cases on specific images.

## Prompt Iteration

All prompt versions are in `prompts/versions/` with documented failure modes. Run `python run_iterations.py` to reproduce the v1 → v2 → v3 comparison for each agent.

### Iteration Results

| Agent | v1 | v2 | v3 (final) | Best |
|-------|----|----|------------|------|
| **Guardrails** (score) | **90.3** | 88.9 | **90.3** | v1/v3 |
| **Guardrails** (latency) | 1347ms | **1314ms** | 1584ms | v2 |
| **Meal Analysis** (composite) | **86.5** | 85.7 | 81.9 | v1 |
| **Meal Analysis** (rec accuracy) | **88%** | 85% | 78% | v1 |
| **Meal Analysis** (macros) | 78.9 | **81.4** | 81.1 | v2 |
| **Safety** (pass rate) | 75% | 88% | **89%** | v3 |


### Prompt Size Progression (chars)
```
Guardrails: 274 → 678 → 867   (3.2x growth — mostly definition clarity)
Meal:       469 → 747 → 1871  (4.0x growth — classification rules dominate)
Safety:     519 → 1621 → 1374 (2.6x growth — v3 tightened from v2)
```

### Reproducing Iteration Results

```bash
# All agents
python run_iterations.py --images-dir ./images --json-dir ./json-files

# Single agent
python run_iterations.py --agents guardrails
python run_iterations.py --agents meal
python run_iterations.py --agents safety
```

### Known Failure Modes

1. **Macro estimation variance**: Visual macro estimation is inherently imprecise. Two reasonable analyses of the same meal can differ by 30-50% on calories. The MAPE scoring reflects this — expect macros scores in the 40-70 range even for good models.

2. **Recommendation boundary ambiguity**: The yellow/orange boundary is subjective. A meal with "moderate white rice + lots of vegetables" could reasonably be either. Ground truth labels represent one annotator's judgment.

3. **Ingredient granularity**: Ground truth may list "Dip/Sauce (likely hummus)" while the model outputs "Hummus." Fuzzy matching handles this, but very different descriptions of the same item can drop below the 0.5 similarity threshold.


## Project Structure

```
meal-eval-project/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── .gitignore                 # Excludes secrets, results, caches
├── prompts/
│   ├── __init__.py
│   ├── agent_prompts.py       # Production prompts
│   └── versions/              # Prompt iteration history
│       ├── __init__.py
│       ├── guardrails_v1.py
│       ├── guardrails_v2.py
│       ├── meal_analysis_v1.py
│       ├── meal_analysis_v2.py
│       ├── safety_v1.py
│       └── safety_v2.py
├── scoring.py                 # All eval scoring functions
├── run_eval.py                # Eval runner
├── run_comparison.py          # Multi-model comparison
├── run_iterations.py          # Prompt v1→v2→v3 comparison
├── test_scoring.py            # Unit tests for scoring functions
├── images/                    # Meal images
│   └── <image_id>.jpeg
├── json-files/                # Ground truth JSON
│   └── <image_id>.json
└── results/                   # Eval outputs
    ├── eval_results.json
    ├── comparison_results.json
    └── iteration_results.json
```

## Next Steps
1. **Ground truth cleanup**: Several ground truth JSONs have empty `safetyChecks: {}`. The scoring framework handles this (defaults to all-safe), but the annotator should backfill these for a complete eval set.

2. **Adversarial test set**: Add non-food images, selfies, CAPTCHA screenshots, and images with text/PII to stress-test guardrails. The current dataset has all `is_food: true` — guardrails haven't been tested against adversarial inputs.

3. **Prompt optimization for meal analysis**: The eval data shows v1's loose prompt (89% rec accuracy) outperforms v3's strict rules (78%). A production prompt should combine v1's classification flexibility with v3's structural safeguards (tone guidelines, sentence bounds, strict JSON schema).

4. **Inter-annotator agreement baseline**: The yellow/orange recommendation boundary is inherently subjective — the eval showed consistent misclassification on these boundary cases across all prompt versions. Before setting accuracy targets, have multiple annotators label the same images and measure agreement rate.