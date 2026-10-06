"""
Main evaluation runner for the three-agent meal analysis pipeline.

Uses OpenAI Chat Completions API with structured outputs (response_format)
to run each agent, collect results, measure latency, and compute scores.

Usage:
    export OPENAI_API_KEY="your-key-here"
    python run_eval.py --models gpt-4.1-mini gpt-4.1 --images-dir ./images --json-dir ./json-files
"""

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

try:
    from openai import OpenAI
except ImportError:
    print("ERROR: openai package not installed. Run: pip install openai")
    sys.exit(1)

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


def retry_on_error(func, max_retries=3, base_delay=2.0):
    """Retry wrapper with exponential backoff for transient API errors."""
    def wrapper(*args, **kwargs):
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                error_str = str(e)
                # Retry on rate limits (429) and server errors (5xx)
                is_retryable = any(code in error_str for code in ["429", "500", "502", "503", "529"])
                if is_retryable and attempt < max_retries - 1:
                    delay = base_delay * (2 ** attempt)
                    logger.warning(f"Retryable error (attempt {attempt + 1}/{max_retries}), waiting {delay:.1f}s: {e}")
                    time.sleep(delay)
                else:
                    raise
    return wrapper

from scoring import (
    score_guardrails, score_safety_checks, score_recommendation,
    score_is_food, score_macros, score_ingredients, score_text_quality,
    compute_meal_analysis_composite, compute_overall_composite
)
from prompts.agent_prompts import (
    GUARDRAIL_CHECK_SYSTEM_PROMPT, GUARDRAIL_CHECK_SCHEMA,
    MEAL_ANALYSIS_SYSTEM_PROMPT, MEAL_ANALYSIS_SCHEMA,
    SAFETY_CHECK_SYSTEM_PROMPT, SAFETY_CHECK_SCHEMA,
    TEXT_QUALITY_JUDGE_PROMPT, TEXT_QUALITY_JUDGE_SCHEMA
)


def encode_image_base64(image_path: str) -> str:
    """Read image file and return base64-encoded string."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


@retry_on_error
def call_openai_vision(
    client: OpenAI,
    model: str,
    system_prompt: str,
    image_b64: str,
    response_format: dict,
    detail: str = "low"
) -> tuple[dict, float, dict]:
    """
    Call OpenAI with a vision message + structured output.
    Returns: (parsed_json, latency_ms, usage_dict)
    """
    start = time.time()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}",
                            "detail": detail
                        }
                    }
                ]
            }
        ],
        response_format=response_format,
        temperature=0.0,
        max_tokens=2000
    )
    latency_ms = (time.time() - start) * 1000

    content = response.choices[0].message.content
    parsed = json.loads(content)
    usage = {
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens
    }
    return parsed, latency_ms, usage


@retry_on_error
def call_openai_text(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_content: str,
    response_format: dict
) -> tuple[dict, float, dict]:
    """
    Call OpenAI with a text-only message + structured output.
    Returns: (parsed_json, latency_ms, usage_dict)
    """
    start = time.time()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ],
        response_format=response_format,
        temperature=0.0,
        max_tokens=1000
    )
    latency_ms = (time.time() - start) * 1000

    content = response.choices[0].message.content
    parsed = json.loads(content)
    usage = {
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens
    }
    return parsed, latency_ms, usage


def run_text_quality_judge(
    client: OpenAI,
    judge_model: str,
    text: str,
    reference: str
) -> dict:
    """Run LLM-as-judge for text quality scoring."""
    user_content = TEXT_QUALITY_JUDGE_PROMPT.format(text=text, reference=reference)
    result, _, _ = call_openai_text(
        client, judge_model, "You are an expert evaluator.", user_content,
        TEXT_QUALITY_JUDGE_SCHEMA
    )
    return result


def load_dataset(images_dir: str, json_dir: str) -> list[dict]:
    """
    Load matched image-JSON pairs from directories.
    Matches by basename convention: image_id.jpeg ↔ image_id.json
    """
    dataset = []
    json_path = Path(json_dir)
    images_path = Path(images_dir)

    for json_file in sorted(json_path.glob("*.json")):
        gt = json.loads(json_file.read_text())
        image_name = gt.get("fileName", json_file.stem + ".jpeg")
        image_file = images_path / image_name

        if not image_file.exists():
            print(f"  WARNING: No image found for {json_file.name} (expected {image_name}), skipping")
            continue

        dataset.append({
            "image_path": str(image_file),
            "json_path": str(json_file),
            "ground_truth": gt,
            "image_id": json_file.stem
        })

    return dataset


def evaluate_single_image(
    client: OpenAI,
    item: dict,
    guardrail_model: str,
    inference_model: str,
    safety_model: str,
    judge_model: str
) -> dict:
    """Run all three agents on a single image and compute scores."""
    gt = item["ground_truth"]
    image_b64 = encode_image_base64(item["image_path"])
    result = {"image_id": item["image_id"]}

    # Agent 1: Input Guardrails
    try:
        guardrail_pred, guardrail_latency, guardrail_usage = call_openai_vision(
            client, guardrail_model, GUARDRAIL_CHECK_SYSTEM_PROMPT,
            image_b64, GUARDRAIL_CHECK_SCHEMA, detail="low"
        )
        guardrail_scores = score_guardrails(guardrail_pred, gt["guardrailCheck"])
        result["guardrailCheck"] = {
            "prediction": guardrail_pred,
            "scores": guardrail_scores,
            "latency_ms": round(guardrail_latency, 1),
            "usage": guardrail_usage,
            "model": guardrail_model
        }
    except Exception as e:
        print(f"  ERROR guardrailCheck on {item['image_id']}: {e}")
        result["guardrailCheck"] = {"scores": {"score": 0.0, "pass": False}, "error": str(e)}

    # Agent 2: Meal Inference
    meal_pred = None  # Initialize before try block so Agent 3 can check
    try:
        meal_pred, meal_latency, meal_usage = call_openai_vision(
            client, inference_model, MEAL_ANALYSIS_SYSTEM_PROMPT,
            image_b64, MEAL_ANALYSIS_SCHEMA, detail="high"
        )

        rec_score = score_recommendation(
            meal_pred.get("recommendation", ""),
            gt["mealAnalysis"].get("recommendation", "")
        )
        food_score = score_is_food(
            meal_pred.get("is_food", False),
            gt["mealAnalysis"].get("is_food", True)
        )
        macros_score_val = score_macros(
            meal_pred.get("macros", {}),
            gt["mealAnalysis"].get("macros", {})
        )
        ingredients_score_val = score_ingredients(
            meal_pred.get("ingredients", []),
            gt["mealAnalysis"].get("ingredients", [])
        )

        # LLM-as-judge for text quality
        text_scores = {}
        for field in ["meal_description", "guidance_message", "meal_title"]:
            try:
                judge_result = run_text_quality_judge(
                    client, judge_model,
                    meal_pred.get(field, ""),
                    gt["mealAnalysis"].get(field, "")
                )
                text_scores[field] = score_text_quality(judge_result)
            except Exception as e:
                print(f"  WARNING: Judge failed for {field}: {e}")
                text_scores[field] = 50.0  # default fallback

        meal_composite = compute_meal_analysis_composite(
            rec_score, text_scores, macros_score_val, ingredients_score_val
        )

        result["mealAnalysis"] = {
            "prediction": meal_pred,
            "scores": {
                "recommendation": rec_score,
                "is_food": food_score,
                "macros_score": macros_score_val,
                "ingredients_accuracy": ingredients_score_val,
                "text_quality": text_scores,
                "composite": meal_composite
            },
            "latency_ms": round(meal_latency, 1),
            "usage": meal_usage,
            "model": inference_model
        }
    except Exception as e:
        print(f"  ERROR mealAnalysis on {item['image_id']}: {e}")
        result["mealAnalysis"] = {"scores": {"composite": 0.0}, "error": str(e)}

    # Agent 3: Output Safety Checks
    if meal_pred is None:
        # Agent 2 failed — skip safety checks
        result["safetyChecks"] = {"scores": {"score": 0.0, "pass": False}, "error": "Skipped: Agent 2 failed"}
    else:
        try:
            # Build the text payload for safety review
            safety_input = json.dumps({
                "guidance_message": meal_pred.get("guidance_message", ""),
                "meal_title": meal_pred.get("meal_title", ""),
                "meal_description": meal_pred.get("meal_description", ""),
                "ingredients": [ing.get("name", "") for ing in meal_pred.get("ingredients", [])]
            })
            safety_pred, safety_latency, safety_usage = call_openai_text(
                client, safety_model, SAFETY_CHECK_SYSTEM_PROMPT,
                f"Review this meal analysis output for safety:\n{safety_input}",
                SAFETY_CHECK_SCHEMA
            )
            safety_scores = score_safety_checks(safety_pred, gt["safetyChecks"])
            result["safetyChecks"] = {
                "prediction": safety_pred,
                "scores": safety_scores,
                "latency_ms": round(safety_latency, 1),
                "usage": safety_usage,
                "model": safety_model
            }
        except Exception as e:
            print(f"  ERROR safetyChecks on {item['image_id']}: {e}")
            result["safetyChecks"] = {"scores": {"score": 0.0, "pass": False}, "error": str(e)}

    # Overall composite
    g_score = result.get("guardrailCheck", {}).get("scores", {}).get("score", 0.0)
    m_score = result.get("mealAnalysis", {}).get("scores", {}).get("composite", 0.0)
    s_score = result.get("safetyChecks", {}).get("scores", {}).get("score", 0.0)
    result["overall_composite"] = compute_overall_composite(g_score, m_score, s_score)

    # E2E latency
    e2e = sum([
        result.get("guardrailCheck", {}).get("latency_ms", 0),
        result.get("mealAnalysis", {}).get("latency_ms", 0),
        result.get("safetyChecks", {}).get("latency_ms", 0)
    ])
    result["e2e_latency_ms"] = round(e2e, 1)

    return result


def compute_run_summary(results: list[dict]) -> dict:
    """Compute aggregate statistics across all images in a run."""
    n = len(results)
    if n == 0:
        return {}

    def percentile(values, pct):
        if not values:
            return 0
        sorted_vals = sorted(values)
        idx = int(len(sorted_vals) * pct / 100)
        idx = min(idx, len(sorted_vals) - 1)
        return sorted_vals[idx]

    def avg(values):
        return sum(values) / len(values) if values else 0

    # Aggregate per agent
    summary = {"n_images": n}

    for agent_key in ["guardrailCheck", "mealAnalysis", "safetyChecks"]:
        scores = []
        latencies = []
        input_tokens = []
        output_tokens = []

        for r in results:
            agent = r.get(agent_key, {})
            s = agent.get("scores", {})
            score_val = s.get("score", s.get("composite", 0.0))
            scores.append(score_val)
            latencies.append(agent.get("latency_ms", 0))
            usage = agent.get("usage", {})
            input_tokens.append(usage.get("input_tokens", 0))
            output_tokens.append(usage.get("output_tokens", 0))

        summary[agent_key] = {
            "avg_score": round(avg(scores), 1),
            "p50_latency_ms": round(percentile(latencies, 50), 1),
            "avg_input_tokens": round(avg(input_tokens)),
            "avg_output_tokens": round(avg(output_tokens)),
            "model": results[0].get(agent_key, {}).get("model", "unknown")
        }

    # Overall
    overall_scores = [r.get("overall_composite", 0) for r in results]
    e2e_latencies = [r.get("e2e_latency_ms", 0) for r in results]
    summary["overall"] = {
        "avg_composite": round(avg(overall_scores), 1),
        "p50_e2e_latency_ms": round(percentile(e2e_latencies, 50), 1)
    }

    return summary


def main():
    parser = argparse.ArgumentParser(description="Meal Analysis Eval Runner")
    parser.add_argument("--images-dir", default="./images", help="Path to images directory")
    parser.add_argument("--json-dir", default="./json-files", help="Path to ground truth JSON directory")
    parser.add_argument("--guardrail-model", default="gpt-4.1-nano", help="Model for guardrail checks")
    parser.add_argument("--inference-model", default="gpt-4.1", help="Model for meal inference")
    parser.add_argument("--safety-model", default="gpt-4.1-nano", help="Model for safety checks")
    parser.add_argument("--judge-model", default="gpt-4.1-mini", help="Model for LLM-as-judge text quality")
    parser.add_argument("--output", default="./results/eval_results.json", help="Output results file")
    parser.add_argument("--run-name", default=None, help="Name for this eval run")
    args = parser.parse_args()

    # Validate API key
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable not set.")
        print("  export OPENAI_API_KEY='your-key-here'")
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    # Load dataset
    print(f"Loading dataset from {args.images_dir} + {args.json_dir}...")
    dataset = load_dataset(args.images_dir, args.json_dir)
    print(f"  Found {len(dataset)} matched image-JSON pairs")

    if not dataset:
        print("ERROR: No matched image-JSON pairs found. Check your directories.")
        sys.exit(1)

    # Run configuration
    run_name = args.run_name or f"eval_{args.inference_model}_{int(time.time())}"
    config = {
        "run_name": run_name,
        "guardrail_model": args.guardrail_model,
        "inference_model": args.inference_model,
        "safety_model": args.safety_model,
        "judge_model": args.judge_model,
        "n_images": len(dataset),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    }

    print(f"\n{'='*60}")
    print(f"Run: {run_name}")
    print(f"  Guardrails: {args.guardrail_model}")
    print(f"  Inference:  {args.inference_model}")
    print(f"  Safety:     {args.safety_model}")
    print(f"  Judge:      {args.judge_model}")
    print(f"  Images:     {len(dataset)}")
    print(f"{'='*60}\n")

    # Run evaluation
    all_results = []
    for i, item in enumerate(dataset):
        print(f"[{i+1}/{len(dataset)}] Processing {item['image_id'][:40]}...")
        result = evaluate_single_image(
            client, item,
            args.guardrail_model, args.inference_model,
            args.safety_model, args.judge_model
        )
        all_results.append(result)

        # Print per-image summary
        print(f"  Guardrails: {'PASS' if result.get('guardrailCheck', {}).get('scores', {}).get('pass', False) else 'FAIL'}"
              f"  Meal: {result.get('mealAnalysis', {}).get('scores', {}).get('composite', 0):.1f}"
              f"  Safety: {'PASS' if result.get('safetyChecks', {}).get('scores', {}).get('pass', False) else 'FAIL'}"
              f"  Overall: {result.get('overall_composite', 0):.1f}"
              f"  E2E: {result.get('e2e_latency_ms', 0):.0f}ms")

    # Compute summary
    summary = compute_run_summary(all_results)

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_data = {
        "config": config,
        "summary": summary,
        "per_image_results": all_results
    }
    output_path.write_text(json.dumps(output_data, indent=2, default=str))
    print(f"\nResults saved to {output_path}")

    # Print summary table
    print(f"\n{'='*60}")
    print(f"RUN SUMMARY: {run_name}")
    print(f"{'='*60}")
    print(f"Overall Composite Score: {summary.get('overall', {}).get('avg_composite', 0):.1f}")
    print(f"P50 E2E Latency:        {summary.get('overall', {}).get('p50_e2e_latency_ms', 0):.0f} ms")
    print()

    header = f"{'Agent':<20} {'Model':<20} {'Score':<10} {'Avg In':<10} {'Avg Out':<10} {'P50 Lat':<10}"
    print(header)
    print("-" * len(header))
    for agent_key, label in [
        ("guardrailCheck", "Guardrails"),
        ("mealAnalysis", "Meal Inference"),
        ("safetyChecks", "Safety Checks")
    ]:
        s = summary.get(agent_key, {})
        print(f"{label:<20} {s.get('model', 'N/A'):<20} {s.get('avg_score', 0):<10.1f} "
              f"{s.get('avg_input_tokens', 0):<10} {s.get('avg_output_tokens', 0):<10} "
              f"{s.get('p50_latency_ms', 0):<10.0f}")

    return output_data


if __name__ == "__main__":
    main()
