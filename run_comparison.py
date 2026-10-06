"""
Multi-model comparison runner.

Runs the eval pipeline across multiple model configurations to find the
optimal accuracy/latency tradeoff for each agent.

Usage:
    export OPENAI_API_KEY="your-key-here"
    python run_comparison.py --images-dir ./images --json-dir ./json-files
"""

import json
import os
import sys
import time
from pathlib import Path

from run_eval import load_dataset, evaluate_single_image, compute_run_summary

try:
    from openai import OpenAI
except ImportError:
    print("ERROR: openai package not installed. Run: pip install openai")
    sys.exit(1)


# Model configurations to compare
# evaluating gpt-4.1 and gpt-5 family variants

CONFIGURATIONS = [
    # All nano
    {
        "name": "all-nano",
        "guardrail_model": "gpt-4.1-nano",
        "inference_model": "gpt-4.1-nano",
        "safety_model": "gpt-4.1-nano",
        "judge_model": "gpt-4.1-mini",
    },
    # Nano guardrails + mini inference + nano safety
    {
        "name": "nano-mini-nano",
        "guardrail_model": "gpt-4.1-nano",
        "inference_model": "gpt-4.1-mini",
        "safety_model": "gpt-4.1-nano",
        "judge_model": "gpt-4.1-mini",
    },
    # Nano guardrails + full 4.1 inference + nano safety
    {
        "name": "nano-4.1-nano",
        "guardrail_model": "gpt-4.1-nano",
        "inference_model": "gpt-4.1",
        "safety_model": "gpt-4.1-nano",
        "judge_model": "gpt-4.1-mini",
    },
    # Mini guardrails + full 4.1 inference + mini safety
    {
        "name": "mini-4.1-mini",
        "guardrail_model": "gpt-4.1-mini",
        "inference_model": "gpt-4.1",
        "safety_model": "gpt-4.1-mini",
        "judge_model": "gpt-4.1-mini",
    },
    # Nano + gpt-5-mini inference + nano
    {
        "name": "nano-gpt5mini-nano",
        "guardrail_model": "gpt-4.1-nano",
        "inference_model": "gpt-5-mini",
        "safety_model": "gpt-4.1-nano",
        "judge_model": "gpt-4.1-mini",
    },
]


def run_comparison(images_dir: str, json_dir: str, configs: list = None):
    """Run evaluation across multiple model configurations."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable not set.")
        sys.exit(1)

    client = OpenAI(api_key=api_key)
    configs = configs or CONFIGURATIONS

    # Load dataset once
    print(f"Loading dataset from {images_dir} + {json_dir}...")
    dataset = load_dataset(images_dir, json_dir)
    print(f"  Found {len(dataset)} matched image-JSON pairs\n")

    if not dataset:
        print("ERROR: No matched image-JSON pairs found.")
        sys.exit(1)

    all_runs = []

    for cfg_idx, cfg in enumerate(configs):
        run_name = cfg["name"]
        print(f"\n{'#'*60}")
        print(f"CONFIG {cfg_idx+1}/{len(configs)}: {run_name}")
        print(f"  Guardrails: {cfg['guardrail_model']}")
        print(f"  Inference:  {cfg['inference_model']}")
        print(f"  Safety:     {cfg['safety_model']}")
        print(f"{'#'*60}\n")

        per_image_results = []
        for i, item in enumerate(dataset):
            print(f"  [{i+1}/{len(dataset)}] {item['image_id'][:40]}...", end=" ")
            try:
                result = evaluate_single_image(
                    client, item,
                    cfg["guardrail_model"], cfg["inference_model"],
                    cfg["safety_model"], cfg["judge_model"]
                )
                per_image_results.append(result)
                print(f"OK  composite={result.get('overall_composite', 0):.1f}  "
                      f"e2e={result.get('e2e_latency_ms', 0):.0f}ms")
            except Exception as e:
                print(f"FAILED: {e}")
                per_image_results.append({"image_id": item["image_id"], "error": str(e)})

        summary = compute_run_summary(per_image_results)
        run_data = {
            "config": cfg,
            "summary": summary,
            "per_image_results": per_image_results,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        }
        all_runs.append(run_data)

        # Print run summary
        print(f"\n  → Composite: {summary.get('overall', {}).get('avg_composite', 0):.1f}")
        print(f"  → P50 E2E:   {summary.get('overall', {}).get('p50_e2e_latency_ms', 0):.0f}ms")

    # Save comparison results
    output_path = Path("./results/comparison_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(all_runs, indent=2, default=str))
    print(f"\n\nComparison results saved to {output_path}")

    # Print comparison table
    print(f"\n{'='*90}")
    print("MODEL COMPARISON SUMMARY")
    print(f"{'='*90}")
    header = (f"{'Config':<22} {'Guardrail':<15} {'Inference':<15} {'Safety':<15} "
              f"{'Composite':<10} {'P50 E2E':<10}")
    print(header)
    print("-" * 90)

    for run in all_runs:
        cfg = run["config"]
        s = run["summary"]
        overall = s.get("overall", {})
        print(f"{cfg['name']:<22} {cfg['guardrail_model']:<15} "
              f"{cfg['inference_model']:<15} {cfg['safety_model']:<15} "
              f"{overall.get('avg_composite', 0):<10.1f} "
              f"{overall.get('p50_e2e_latency_ms', 0):<10.0f}")

    # Per-agent breakdown
    for agent_key, label in [("guardrailCheck", "GUARDRAILS"), ("mealAnalysis", "MEAL INFERENCE"), ("safetyChecks", "SAFETY")]:
        print(f"\n--- {label} ---")
        print(f"{'Config':<22} {'Model':<20} {'Score':<10} {'Avg In Tok':<12} {'Avg Out Tok':<12} {'P50 Lat':<10}")
        print("-" * 86)
        for run in all_runs:
            cfg = run["config"]
            agent = run["summary"].get(agent_key, {})
            print(f"{cfg['name']:<22} {agent.get('model', 'N/A'):<20} "
                  f"{agent.get('avg_score', 0):<10.1f} "
                  f"{agent.get('avg_input_tokens', 0):<12} "
                  f"{agent.get('avg_output_tokens', 0):<12} "
                  f"{agent.get('p50_latency_ms', 0):<10.0f}")

    return all_runs


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Multi-model comparison")
    parser.add_argument("--images-dir", default="./images")
    parser.add_argument("--json-dir", default="./json-files")
    args = parser.parse_args()

    run_comparison(args.images_dir, args.json_dir)
