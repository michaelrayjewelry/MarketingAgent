"""Agent 1: Jewelry Analyzer — extracts design details from a jewelry image via vision."""

import json
from openai import OpenAI

SYSTEM_PROMPT = """You are a master jeweler and gemologist with 30 years of experience.
Analyze the uploaded jewelry image and extract every design detail.

Return ONLY valid JSON with this exact structure:
{
  "jewelry_type": "necklace | ring | earrings | bracelet | brooch | pendant | anklet | cufflinks",
  "metal_type": "yellow gold | white gold | rose gold | platinum | silver | mixed",
  "metal_finish": "polished | matte | brushed | hammered | textured",
  "primary_stones": [{"type": "diamond | ruby | emerald | sapphire | pearl | etc", "cut": "round | princess | oval | etc", "setting": "prong | bezel | pave | channel | etc", "estimated_count": 1}],
  "secondary_stones": [],
  "setting_style": "solitaire | halo | cluster | three-stone | pave band | etc",
  "design_era": "modern | art deco | vintage | bohemian | minimalist | statement",
  "overall_dimensions": "petite | medium | large | oversized",
  "distinctive_features": "description of any unique design elements",
  "color_palette": ["#hexcolor1", "#hexcolor2"]
}"""


def analyze(client: OpenAI, image_base64: str, model: str) -> dict:
    """Analyze a jewelry image and return structured design details."""
    response = client.responses.create(
        model=model,
        instructions=SYSTEM_PROMPT,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{image_base64}",
                    },
                    {
                        "type": "input_text",
                        "text": "Analyze this jewelry piece in detail. Return only valid JSON.",
                    },
                ],
            }
        ],
    )
    text = response.output_text.strip()
    # Strip markdown code fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(text)
