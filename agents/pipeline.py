"""Full Design-to-Photoshoot pipeline orchestrating all 3 agents + image generation."""

import base64
import logging

from openai import OpenAI

from agents.jewelry_analyzer import analyze
from agents.prompt_composer import compose
from agents.qa_validator import validate
from config import (
    ANALYSIS_MODEL,
    COMPOSITION_MODEL,
    IMAGE_MODEL,
    MAX_RETRIES,
    QA_MODEL,
    QA_PASS_THRESHOLD,
)

logger = logging.getLogger(__name__)


def run_pipeline(
    client: OpenAI,
    image_base64: str,
    model_gender: str,
    model_ethnicity: str,
    model_age_range: str,
    mood_expression: str,
    environment: str,
    brand_color: str = "",
) -> dict:
    """Run the full design-to-photoshoot pipeline.

    Returns a dict with the generated image (base64), validation scores,
    and pipeline metadata.
    """
    # Step 1: Jewelry Analysis
    logger.info("Step 1: Analyzing jewelry design...")
    jewelry_analysis = analyze(client, image_base64, model=ANALYSIS_MODEL)
    logger.info("Jewelry analysis complete: %s", jewelry_analysis.get("jewelry_type"))

    retry_guidance = ""
    attempt = 0

    while attempt <= MAX_RETRIES:
        attempt += 1
        logger.info("Attempt %d/%d", attempt, MAX_RETRIES + 1)

        # Step 2: Compose image generation prompt
        logger.info("Step 2: Composing photoshoot prompt...")
        image_prompt = compose(
            client,
            jewelry_analysis=jewelry_analysis,
            model_gender=model_gender,
            model_ethnicity=model_ethnicity,
            model_age_range=model_age_range,
            mood_expression=mood_expression,
            environment=environment,
            brand_color=brand_color,
            model=COMPOSITION_MODEL,
            retry_guidance=retry_guidance,
        )
        logger.info("Prompt composed (%d chars)", len(image_prompt))

        # Step 3: Generate image
        logger.info("Step 3: Generating photoshoot image...")
        image_response = client.images.generate(
            model=IMAGE_MODEL,
            prompt=image_prompt,
            n=1,
            size="1024x1024",
            response_format="b64_json",
        )
        generated_b64 = image_response.data[0].b64_json

        # Step 4: QA Validation
        logger.info("Step 4: Validating generated image...")
        qa_result = validate(
            client,
            original_image_b64=image_base64,
            generated_image_b64=generated_b64,
            model=QA_MODEL,
            threshold=QA_PASS_THRESHOLD,
        )
        logger.info(
            "QA result: pass=%s score=%.2f",
            qa_result.get("pass"),
            qa_result.get("overall_score", 0),
        )

        if qa_result.get("pass", False):
            return {
                "success": True,
                "image_base64": generated_b64,
                "jewelry_analysis": jewelry_analysis,
                "prompt_used": image_prompt,
                "qa_scores": qa_result,
                "attempts": attempt,
            }

        # Retry with guidance
        retry_guidance = qa_result.get("retry_guidance", "Improve overall quality.")
        logger.warning("QA failed, retrying with guidance: %s", retry_guidance)

    # All retries exhausted
    return {
        "success": False,
        "image_base64": generated_b64,
        "jewelry_analysis": jewelry_analysis,
        "prompt_used": image_prompt,
        "qa_scores": qa_result,
        "attempts": attempt,
        "error": "QA validation did not pass after maximum retries.",
    }
