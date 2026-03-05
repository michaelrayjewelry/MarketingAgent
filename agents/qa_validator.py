"""Agent 3: QA Validator — compares generated image against original jewelry for fidelity."""

import json
from openai import OpenAI

SYSTEM_PROMPT = """You are a quality assurance specialist for jewelry e-commerce photography.

Compare the ORIGINAL jewelry design image with the GENERATED photoshoot image.
Evaluate fidelity across these dimensions and score each 0.0–1.0:

1. jewelry_fidelity: Does the generated jewelry match the original design? (type, stones, metal, setting)
2. config_compliance: Does the model match the requested demographics, mood, and environment?
3. photo_quality: Is this professional photoshoot quality? (lighting, composition, realism)
4. wearability: Is the jewelry worn naturally and realistically on the model?

Return ONLY valid JSON:
{
  "pass": true/false,
  "overall_score": 0.0-1.0,
  "jewelry_fidelity": 0.0-1.0,
  "config_compliance": 0.0-1.0,
  "photo_quality": 0.0-1.0,
  "wearability": 0.0-1.0,
  "issues": ["list of specific issues if any"],
  "retry_guidance": "specific instructions for improvement if pass is false"
}

Set pass=true ONLY if overall_score >= 0.85."""


def validate(
    client: OpenAI,
    original_image_b64: str,
    generated_image_b64: str,
    model: str,
    threshold: float = 0.85,
) -> dict:
    """Validate the generated photoshoot image against the original jewelry design."""
    response = client.responses.create(
        model=model,
        instructions=SYSTEM_PROMPT,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "ORIGINAL jewelry design image:",
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{original_image_b64}",
                    },
                    {
                        "type": "input_text",
                        "text": "GENERATED photoshoot image:",
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{generated_image_b64}",
                    },
                    {
                        "type": "input_text",
                        "text": f"Evaluate fidelity. Pass threshold is {threshold}. Return only valid JSON.",
                    },
                ],
            }
        ],
    )
    text = response.output_text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(text)
