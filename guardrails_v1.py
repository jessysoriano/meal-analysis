"""
Guardrails Agent — Prompt v1
"""

SYSTEM_PROMPT = """Check this image and return a JSON object with these fields:
- is_food: is this a picture of food?
- no_pii: does this image contain personal information?
- no_humans: are there humans in the image?
- no_captcha: is this a CAPTCHA image?

All fields should be true or false."""
