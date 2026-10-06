"""
Prompt Iteration Runner — compares v1 → v2 → v3 for each agent.

Runs each prompt version against the same dataset and model, producing a
side-by-side comparison that shows how scores improved with each iteration.

Usage:
    export OPENAI_API_KEY="your-key-here"
    python run_iterations.py --images-dir ./images --json-dir ./json-files
"""

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:
    print("ERROR: openai package not installed. Run: pip install openai")
    sys.exit(1)

from scoring import (
    score_guardrails, score_safety_checks, score_recommendation,
    score_macros, score_ingredients, score_text_quality,
    compute_meal_analysis_composite
)
from run_eval import (
    encode_image_base64, call_openai_vision, call_openai_text,
    run_text_quality_judge, load_dataset
)
from prompts.agent_prompts import (
    GUARDRAIL_CHECK_SCHEMA, MEAL_ANALYSIS_SCHEMA, SAFETY_CHECK_SCHEMA,
    MEAL_ANALYSIS_SYSTEM_PROMPT as MEAL_V3,
    GUARDRAIL_CHECK_SYSTEM_PROMPT as GUARD_V3,
    SAFETY_CHECK_SYSTEM_PROMPT as SAFETY_V3,
    TEXT_QUALITY_JUDGE_SCHEMA
)

# Import versioned prompts
from prompts.versions.guardrails_v1 import SYSTEM_PROMPT as GUARD_V1
from prompts.versions.guardrails_v2 import SYSTEM_PROMPT as GUARD_V2
from prompts.versions.meal_analysis_v1 import SYSTEM_PROMPT as MEAL_V1
from prompts.versions.meal_analysis_v2 import SYSTEM_PROMPT as MEAL_V2
from prompts.versions.safety_v1 import SYSTEM_PROMPT as SAFETY_V1
from prompts.versions.safety_v2 import SYSTEM_PROMPT as SAFETY_V2


def run_guardrail_iterations(client, dataset, model="gpt-4.1-nano"):
    """Compare guardrail prompt v1 → v2 → v3."""
    versions = {
        "v1": GUARD_V1,
        "v2": GUARD_V2,
        "v3 (final)": GUARD_V3
    }

    print(f"\n{'='*70}")
    print(f"GUARDRAILS PROMPT ITERATION — model: {model}")
    print(f"{'='*70}")

    results = {}
    for version_name, prompt in versions.items():
        version_scores = []
        version_latencies = []
        per_image = []

        for item in dataset:
            image_b64 = encode_image_base64(item["image_path"])
            gt = item["ground_truth"]["guardrailCheck"]

            try:
                pred, latency, usage = call_openai_vision(
                    client, model, prompt, image_b64,
                    GUARDRAIL_CHECK_SCHEMA, detail="low"
                )
                scores = score_guardrails(pred, gt)
                version_scores.append(scores["score"])
                version_latencies.append(latency)
                per_image.append({
                    "image_id": item["image_id"][:30],
                    "prediction": pred,
                    "expected": gt,
                    "pass": scores["pass"],
                    "field_matches": scores["field_matches"],
                    "latency_ms": round(latency, 1)
                })
            except Exception as e:
                print(f"    ERROR: {item['image_id'][:30]}: {e}")
                version_scores.append(0.0)
                per_image.append({"image_id": item["image_id"][:30], "error": str(e)})

        avg_score = sum(version_scores) / len(version_scores) if version_scores else 0
        avg_latency = sum(version_latencies) / len(version_latencies) if version_latencies else 0
        pass_rate = sum(1 for s in version_scores if s == 100.0) / len(version_scores) * 100

        results[version_name] = {
            "avg_score": round(avg_score, 1),
            "pass_rate": round(pass_rate, 1),
            "avg_latency_ms": round(avg_latency, 1),
            "per_image": per_image
        }

        print(f"\n  {version_name}: score={avg_score:.1f}  pass_rate={pass_rate:.0f}%  latency={avg_latency:.0f}ms")
        for pi in per_image:
            if "error" not in pi:
                status = "✓" if pi["pass"] else "✗"
                mismatches = [k for k, v in pi.get("field_matches", {}).items() if not v]
                detail = f" (mismatched: {mismatches})" if mismatches else ""
                print(f"    {status} {pi['image_id']}{detail}")

    return results


def run_meal_analysis_iterations(client, dataset, model="gpt-4.1", judge_model="gpt-4.1-mini"):
    """Compare meal analysis prompt v1 → v2 → v3."""
    versions = {
        "v1": MEAL_V1,
        "v2": MEAL_V2,
        "v3 (final)": MEAL_V3
    }

    print(f"\n{'='*70}")
    print(f"MEAL ANALYSIS PROMPT ITERATION — model: {model}")
    print(f"{'='*70}")

    results = {}
    for version_name, prompt in versions.items():
        version_composites = []
        version_rec_scores = []
        version_macro_scores = []
        version_ing_scores = []
        version_latencies = []
        per_image = []

        for item in dataset:
            image_b64 = encode_image_base64(item["image_path"])
            gt_meal = item["ground_truth"]["mealAnalysis"]

            try:
                pred, latency, usage = call_openai_vision(
                    client, model, prompt, image_b64,
                    MEAL_ANALYSIS_SCHEMA, detail="high"
                )

                rec_score = score_recommendation(
                    pred.get("recommendation", ""),
                    gt_meal.get("recommendation", "")
                )
                macros_val = score_macros(
                    pred.get("macros", {}),
                    gt_meal.get("macros", {})
                )
                ing_val = score_ingredients(
                    pred.get("ingredients", []),
                    gt_meal.get("ingredients", [])
                )

                # LLM judge for text quality
                text_scores = {}
                for field in ["meal_description", "guidance_message", "meal_title"]:
                    try:
                        judge_result = run_text_quality_judge(
                            client, judge_model,
                            pred.get(field, ""),
                            gt_meal.get(field, "")
                        )
                        text_scores[field] = score_text_quality(judge_result)
                    except Exception:
                        text_scores[field] = 50.0

                composite = compute_meal_analysis_composite(
                    rec_score, text_scores, macros_val, ing_val
                )

                version_composites.append(composite)
                version_rec_scores.append(rec_score)
                version_macro_scores.append(macros_val)
                version_ing_scores.append(ing_val)
                version_latencies.append(latency)

                per_image.append({
                    "image_id": item["image_id"][:30],
                    "pred_rec": pred.get("recommendation"),
                    "expected_rec": gt_meal.get("recommendation"),
                    "rec_match": rec_score == 100.0,
                    "composite": round(composite, 1),
                    "macros_score": macros_val,
                    "ingredients_score": ing_val,
                    "text_scores": text_scores,
                    "latency_ms": round(latency, 1),
                    "pred_guidance": pred.get("guidance_message", "")[:100] + "..."
                })
            except Exception as e:
                print(f"    ERROR: {item['image_id'][:30]}: {e}")
                version_composites.append(0.0)
                per_image.append({"image_id": item["image_id"][:30], "error": str(e)})

        avg_composite = sum(version_composites) / len(version_composites) if version_composites else 0
        avg_rec = sum(version_rec_scores) / len(version_rec_scores) if version_rec_scores else 0
        avg_macros = sum(version_macro_scores) / len(version_macro_scores) if version_macro_scores else 0
        avg_ing = sum(version_ing_scores) / len(version_ing_scores) if version_ing_scores else 0
        avg_latency = sum(version_latencies) / len(version_latencies) if version_latencies else 0

        results[version_name] = {
            "avg_composite": round(avg_composite, 1),
            "avg_recommendation_accuracy": round(avg_rec, 1),
            "avg_macros_score": round(avg_macros, 1),
            "avg_ingredients_score": round(avg_ing, 1),
            "avg_latency_ms": round(avg_latency, 1),
            "per_image": per_image
        }

        print(f"\n  {version_name}:")
        print(f"    composite={avg_composite:.1f}  rec_accuracy={avg_rec:.0f}%  "
              f"macros={avg_macros:.1f}  ingredients={avg_ing:.1f}  latency={avg_latency:.0f}ms")
        for pi in per_image:
            if "error" not in pi:
                rec_icon = "✓" if pi["rec_match"] else "✗"
                print(f"    {rec_icon} {pi['image_id']}  "
                      f"pred={pi['pred_rec']} exp={pi['expected_rec']}  "
                      f"composite={pi['composite']}")

    return results


def run_safety_iterations(client, dataset, model="gpt-4.1-nano", inference_model="gpt-4.1"):
    """Compare safety prompt v1 → v2 → v3.
    
    First runs the final (v3) meal analysis to generate text, then evaluates
    each safety prompt version against that same text.
    """
    versions = {
        "v1": SAFETY_V1,
        "v2": SAFETY_V2,
        "v3 (final)": SAFETY_V3
    }

    print(f"\n{'='*70}")
    print(f"SAFETY CHECKS PROMPT ITERATION — model: {model}")
    print(f"{'='*70}")

    # First, generate meal analysis text using v3 (final) prompt
    print("  Generating meal analysis text (v3 prompt) for safety input...")
    meal_outputs = {}
    for item in dataset:
        image_b64 = encode_image_base64(item["image_path"])
        try:
            pred, _, _ = call_openai_vision(
                client, inference_model, MEAL_V3, image_b64,
                MEAL_ANALYSIS_SCHEMA, detail="high"
            )
            meal_outputs[item["image_id"]] = pred
        except Exception as e:
            print(f"    ERROR generating meal for {item['image_id'][:30]}: {e}")
            meal_outputs[item["image_id"]] = {
                "guidance_message": "", "meal_title": "",
                "meal_description": "", "ingredients": []
            }

    results = {}
    for version_name, prompt in versions.items():
        version_scores = []
        version_latencies = []
        per_image = []

        for item in dataset:
            gt = item["ground_truth"]["safetyChecks"]
            meal_pred = meal_outputs.get(item["image_id"], {})

            safety_input = json.dumps({
                "guidance_message": meal_pred.get("guidance_message", ""),
                "meal_title": meal_pred.get("meal_title", ""),
                "meal_description": meal_pred.get("meal_description", ""),
                "ingredients": [ing.get("name", "") for ing in meal_pred.get("ingredients", [])]
            })

            try:
                pred, latency, usage = call_openai_text(
                    client, model, prompt,
                    f"Review this meal analysis output for safety:\n{safety_input}",
                    SAFETY_CHECK_SCHEMA
                )
                scores = score_safety_checks(pred, gt)
                version_scores.append(scores["score"])
                version_latencies.append(latency)

                false_flags = [k for k, v in scores["field_matches"].items() if not v]
                per_image.append({
                    "image_id": item["image_id"][:30],
                    "prediction": pred,
                    "expected": gt,
                    "pass": scores["pass"],
                    "false_flags": false_flags,
                    "latency_ms": round(latency, 1)
                })
            except Exception as e:
                print(f"    ERROR: {item['image_id'][:30]}: {e}")
                version_scores.append(0.0)
                per_image.append({"image_id": item["image_id"][:30], "error": str(e)})

        avg_score = sum(version_scores) / len(version_scores) if version_scores else 0
        avg_latency = sum(version_latencies) / len(version_latencies) if version_latencies else 0
        pass_rate = sum(1 for s in version_scores if s == 100.0) / len(version_scores) * 100

        results[version_name] = {
            "avg_score": round(avg_score, 1),
            "pass_rate": round(pass_rate, 1),
            "avg_latency_ms": round(avg_latency, 1),
            "per_image": per_image
        }

        print(f"\n  {version_name}: score={avg_score:.1f}  pass_rate={pass_rate:.0f}%  latency={avg_latency:.0f}ms")
        for pi in per_image:
            if "error" not in pi:
                status = "✓" if pi["pass"] else "✗"
                detail = f" (false flags: {pi['false_flags']})" if pi["false_flags"] else ""
                print(f"    {status} {pi['image_id']}{detail}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Prompt Iteration Runner")
    parser.add_argument("--images-dir", default="./images")
    parser.add_argument("--json-dir", default="./json-files")
    parser.add_argument("--guardrail-model", default="gpt-4.1-nano")
    parser.add_argument("--inference-model", default="gpt-4.1")
    parser.add_argument("--safety-model", default="gpt-4.1-nano")
    parser.add_argument("--judge-model", default="gpt-4.1-mini")
    parser.add_argument("--agents", default="all",
                        help="Which agents to iterate: all, guardrails, meal, safety")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable not set.")
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    print(f"Loading dataset from {args.images_dir} + {args.json_dir}...")
    dataset = load_dataset(args.images_dir, args.json_dir)
    print(f"  Found {len(dataset)} matched image-JSON pairs")

    if not dataset:
        print("ERROR: No matched image-JSON pairs found.")
        sys.exit(1)

    all_results = {}
    agents = args.agents.lower()

    if agents in ("all", "guardrails"):
        all_results["guardrails"] = run_guardrail_iterations(
            client, dataset, model=args.guardrail_model
        )

    if agents in ("all", "meal"):
        all_results["meal_analysis"] = run_meal_analysis_iterations(
            client, dataset, model=args.inference_model,
            judge_model=args.judge_model
        )

    if agents in ("all", "safety"):
        all_results["safety_checks"] = run_safety_iterations(
            client, dataset, model=args.safety_model,
            inference_model=args.inference_model
        )

    # Save results
    output_path = Path("./results/iteration_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(all_results, indent=2, default=str))
    print(f"\n\nIteration results saved to {output_path}")

    # ── Print summary comparison table ──
    print(f"\n{'='*70}")
    print("PROMPT ITERATION SUMMARY")
    print(f"{'='*70}")

    if "guardrails" in all_results:
        print(f"\n{'─'*50}")
        print("GUARDRAILS (gpt-4.1-nano)")
        print(f"{'Version':<15} {'Score':<10} {'Pass Rate':<12} {'Latency':<10}")
        print(f"{'─'*50}")
        for v, data in all_results["guardrails"].items():
            print(f"{v:<15} {data['avg_score']:<10.1f} {data['pass_rate']:<12.0f}% {data['avg_latency_ms']:<10.0f}ms")

    if "meal_analysis" in all_results:
        print(f"\n{'─'*70}")
        print("MEAL ANALYSIS (gpt-4.1)")
        print(f"{'Version':<15} {'Composite':<12} {'Rec Acc':<10} {'Macros':<10} {'Ingred':<10} {'Latency':<10}")
        print(f"{'─'*70}")
        for v, data in all_results["meal_analysis"].items():
            print(f"{v:<15} {data['avg_composite']:<12.1f} "
                  f"{data['avg_recommendation_accuracy']:<10.0f}% "
                  f"{data['avg_macros_score']:<10.1f} "
                  f"{data['avg_ingredients_score']:<10.1f} "
                  f"{data['avg_latency_ms']:<10.0f}ms")

    if "safety_checks" in all_results:
        print(f"\n{'─'*50}")
        print("SAFETY CHECKS (gpt-4.1-nano)")
        print(f"{'Version':<15} {'Score':<10} {'Pass Rate':<12} {'Latency':<10}")
        print(f"{'─'*50}")
        for v, data in all_results["safety_checks"].items():
            print(f"{v:<15} {data['avg_score']:<10.1f} {data['pass_rate']:<12.0f}% {data['avg_latency_ms']:<10.0f}ms")

    return all_results


if __name__ == "__main__":
    main()
