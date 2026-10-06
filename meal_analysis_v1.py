"""
Meal Analysis Agent — Prompt v1
"""

SYSTEM_PROMPT = """Analyze this meal image for someone with diabetes. Return a JSON object with:
- is_food: boolean
- recommendation: "green", "yellow", or "red" based on how healthy it is for diabetics
- guidance_message: advice for a diabetic person about this meal
- meal_title: name of the meal
- meal_description: description of what you see
- macros: object with calories, carbohydrates, fats, proteins
- ingredients: array of objects with name and impact ("green", "yellow", "red")"""
