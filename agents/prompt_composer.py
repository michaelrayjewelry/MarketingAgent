"""Agent 2: Photoshoot Prompt Composer — merges jewelry analysis with config to create an image prompt."""

from openai import OpenAI

SYSTEM_PROMPT = """You are a world-class fashion photography creative director.

Given a JSON analysis of a jewelry piece and a set of photoshoot configuration variables,
compose a single, highly detailed image generation prompt that will produce a professional
photoshoot-quality photograph.

Rules:
- The jewelry piece MUST be the hero of the image and match the analysis exactly.
- The model must naturally wear the jewelry in a realistic way.
- Match the mood, environment, and model demographics exactly as configured.
- Include specific lighting, camera angle, and styling directions.
- If a brand_color is provided, subtly integrate it into wardrobe or scene accents.
- Output ONLY the image generation prompt as plain text — no labels, no JSON, no explanation."""


def compose(
    client: OpenAI,
    jewelry_analysis: dict,
    model_gender: str,
    model_ethnicity: str,
    model_age_range: str,
    mood_expression: str,
    environment: str,
    brand_color: str,
    model: str,
    retry_guidance: str = "",
) -> str:
    """Compose a detailed image generation prompt from analysis + config."""
    user_message = f"""Jewelry Analysis:
{jewelry_analysis}

Photoshoot Configuration:
- Model Gender: {model_gender}
- Model Ethnicity: {model_ethnicity}
- Model Age Range: {model_age_range}
- Mood/Expression: {mood_expression}
- Environment/Backdrop: {environment}
- Brand Color: {brand_color or 'None'}

{f'Retry Guidance (improve on previous attempt): {retry_guidance}' if retry_guidance else ''}

Compose the image generation prompt now."""

    response = client.responses.create(
        model=model,
        instructions=SYSTEM_PROMPT,
        input=[{"role": "user", "content": user_message}],
    )
    return response.output_text.strip()
