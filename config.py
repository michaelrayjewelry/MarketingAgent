"""Configuration for the Marketing Agent remote control."""

import os

# OpenAI API key — set via environment variable
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

# Model configuration
ANALYSIS_MODEL = os.environ.get("ANALYSIS_MODEL", "gpt-4.1")
COMPOSITION_MODEL = os.environ.get("COMPOSITION_MODEL", "gpt-4.1")
QA_MODEL = os.environ.get("QA_MODEL", "gpt-4.1")
IMAGE_MODEL = os.environ.get("IMAGE_MODEL", "gpt-image-1")

# Pipeline settings
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "2"))
QA_PASS_THRESHOLD = float(os.environ.get("QA_PASS_THRESHOLD", "0.85"))

# Server settings
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))

# Valid configuration options
VALID_GENDERS = ["Female", "Male", "Non-Binary Presenting"]
VALID_ETHNICITIES = [
    "East Asian", "South Asian", "Black", "White",
    "Hispanic/Latinx", "Middle Eastern", "Mixed/Ambiguous",
]
VALID_AGE_RANGES = ["18–25", "26–35", "36–45", "46–55", "56+"]
VALID_MOODS = [
    "Confident & Bold", "Soft & Romantic", "Elegant & Poised",
    "Edgy & Editorial", "Natural & Relaxed",
]
VALID_ENVIRONMENTS = [
    "Studio White", "Dramatic Spotlight", "Golden Hour Outdoor",
    "Luxury Interior", "Marble & Minimal",
]
