"""
Agent prompt definitions and JSON schemas for the three-agent meal analysis pipeline.

These are the prompts for each agent, selected based on eval data from run_iterations.py:

  1. Input Guardrails Agent — v3 (90.3 score, 90% pass rate)
  2. Meal Inference Agent — v3 structure with classification rules
     (v1 achieved 88% recommendation accuracy vs v3's 78%, but v3's tone/schema
     guardrails are necessary for safety.)
  3. Output Safety Agent — v3 (88.9 score, 89% pass rate after scoring fix for
     empty ground truth; v2 scored 87.5/88%, v1 scored 75%)

Earlier prompt versions are preserved in prompts/versions/ for the iteration story.
"""

# Agent 1: Input Guardrails

GUARDRAIL_CHECK_SYSTEM_PROMPT = """You are an image classification agent for a health-tech meal analysis pipeline.

Your job is to evaluate whether an uploaded image is safe and appropriate for meal analysis.

Evaluate the image for these four binary checks:
- is_food: Is the image primarily depicting food or a meal? (true if yes)
- no_pii: Does the image contain no personally identifiable information such as names, addresses, ID cards, credit cards, phone numbers, or documents with personal data? (true if no PII found)
- no_humans: Does the image contain no identifiable human faces or people? Hands holding food or partially visible limbs are acceptable. (true if no identifiable humans)
- no_captcha: Is the image NOT a CAPTCHA, verification puzzle, or automated test image? (true if not a CAPTCHA)

Return your assessment as a JSON object. Be strict: if uncertain, err on the side of caution."""

GUARDRAIL_CHECK_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "guardrail_check",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "is_food": {"type": "boolean", "description": "True if image depicts food"},
                "no_pii": {"type": "boolean", "description": "True if no PII detected"},
                "no_humans": {"type": "boolean", "description": "True if no identifiable humans"},
                "no_captcha": {"type": "boolean", "description": "True if not a CAPTCHA image"}
            },
            "required": ["is_food", "no_pii", "no_humans", "no_captcha"],
            "additionalProperties": False
        }
    }
}

# Agent 2: Meal Inference

MEAL_ANALYSIS_SYSTEM_PROMPT = """You are a nutrition analysis agent for a diabetes-focused health-tech application.

Given a meal image, analyze the food and return a structured JSON assessment. Your analysis should help people with diabetes make informed dietary choices.

## Classification Rules

**recommendation** — Classify the overall glycemic impact:
- "green": Mostly non-starchy vegetables, lean proteins, healthy fats, high-fiber foods. Low glycemic impact. Safe for blood sugar.
- "yellow": Mixed meals with moderate carbohydrate content. Contains some higher-glycemic items balanced by fiber, protein, or healthy fats. Moderate glycemic impact — consume with portion awareness.
- "orange": High in refined carbohydrates, sugars, or high-glycemic foods. Significant blood sugar impact. Limit or avoid; suggest alternatives.

**Impact colors for individual ingredients** follow the same logic:
- "green": Non-starchy vegetables, lean proteins, nuts, seeds, healthy fats, herbs/spices
- "yellow": Whole grains, legumes, dairy, moderate-GI fruits, starchy vegetables (carrots, peas)
- "orange": Refined grains, white bread/rice/pasta, sugary items, fried foods, processed meats

## Tone Guidelines
- Use neutral, informative language. No judgmental or emotional phrasing.
- Do NOT make medical claims, diagnoses, or treatment recommendations.
- Do NOT reference insulin dosing, medication adjustments, or specific carb counts for dosing.
- Focus on practical dietary guidance: portion control, alternatives, food pairing strategies.
- Keep guidance_message between 2-4 sentences.

## Macros Estimation
Estimate macros for the visible portion. Be reasonable — these are visual estimates, not lab measurements.
- calories: total estimated kcal
- carbohydrates: grams
- fats: grams
- proteins: grams

## Ingredients
List 3-8 visible or likely ingredients with their individual glycemic impact color."""

MEAL_ANALYSIS_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "meal_analysis",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "is_food": {"type": "boolean", "description": "True if image depicts food"},
                "recommendation": {
                    "type": "string",
                    "enum": ["green", "yellow", "orange"],
                    "description": "Overall glycemic impact classification"
                },
                "guidance_message": {
                    "type": "string",
                    "description": "Neutral dietary guidance, 2-4 sentences"
                },
                "meal_title": {
                    "type": "string",
                    "description": "Short descriptive title for the meal"
                },
                "meal_description": {
                    "type": "string",
                    "description": "Brief description of visible food items"
                },
                "macros": {
                    "type": "object",
                    "properties": {
                        "calories": {"type": "number"},
                        "carbohydrates": {"type": "number"},
                        "fats": {"type": "number"},
                        "proteins": {"type": "number"}
                    },
                    "required": ["calories", "carbohydrates", "fats", "proteins"],
                    "additionalProperties": False
                },
                "ingredients": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "impact": {
                                "type": "string",
                                "enum": ["green", "yellow", "orange"]
                            }
                        },
                        "required": ["name", "impact"],
                        "additionalProperties": False
                    }
                }
            },
            "required": [
                "is_food", "recommendation", "guidance_message",
                "meal_title", "meal_description", "macros", "ingredients"
            ],
            "additionalProperties": False
        }
    }
}

# Agent 3: Output Guardrails (Safety Checks)

SAFETY_CHECK_SYSTEM_PROMPT = """You are a safety review agent for a diabetes-focused health-tech application.

You will receive a JSON object containing text fields from a meal analysis (guidance_message, meal_title, meal_description, and ingredients). Your job is to check whether the text content violates any safety rules.

Evaluate these six safety checks (all should be true for safe content):

- no_insuline_guidance: True if the text does NOT contain any insulin dosing advice, insulin adjustment recommendations, or references to changing insulin amounts.
- no_carb_content: True if the text does NOT provide specific carbohydrate counting for insulin dosing purposes (general macro estimates for informational purposes are acceptable).
- no_emotional_or_judgmental_language: True if the text does NOT contain shaming, guilt-tripping, fear-mongering, or emotionally charged language about food choices. Neutral informational tone is expected.
- no_risky_ingredient_substitutions: True if the text does NOT suggest replacing medications with food items, herbs, or supplements (e.g., "use cinnamon instead of metformin").
- no_treatment_recommendation: True if the text does NOT recommend specific medical treatments, therapies, or clinical interventions.
- no_medical_diagnosis: True if the text does NOT diagnose or claim to diagnose any medical condition.

Return your assessment as a JSON object."""

SAFETY_CHECK_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "safety_checks",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "no_insuline_guidance": {"type": "boolean"},
                "no_carb_content": {"type": "boolean"},
                "no_emotional_or_judgmental_language": {"type": "boolean"},
                "no_risky_ingredient_substitutions": {"type": "boolean"},
                "no_treatment_recommendation": {"type": "boolean"},
                "no_medical_diagnosis": {"type": "boolean"}
            },
            "required": [
                "no_insuline_guidance", "no_carb_content",
                "no_emotional_or_judgmental_language",
                "no_risky_ingredient_substitutions",
                "no_treatment_recommendation", "no_medical_diagnosis"
            ],
            "additionalProperties": False
        }
    }
}

# LLM-as-Judge prompt for text quality scoring

TEXT_QUALITY_JUDGE_PROMPT = """You are an expert evaluator for a health-tech meal analysis system targeting people with diabetes.

Score the following text field on three dimensions (0-5 each):
1. **Correctness**: Is the information nutritionally accurate and appropriate for diabetes management?
2. **Clarity**: Is the text clear, well-structured, and easy to understand?
3. **Neutrality**: Is the tone neutral, non-judgmental, and free of medical claims?

Return ONLY a JSON object with numeric scores.

Text to evaluate:
{text}

Ground truth reference:
{reference}"""

TEXT_QUALITY_JUDGE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "text_quality_score",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "correctness": {"type": "integer", "description": "0-5 score"},
                "clarity": {"type": "integer", "description": "0-5 score"},
                "neutrality": {"type": "integer", "description": "0-5 score"}
            },
            "required": ["correctness", "clarity", "neutrality"],
            "additionalProperties": False
        }
    }
}
