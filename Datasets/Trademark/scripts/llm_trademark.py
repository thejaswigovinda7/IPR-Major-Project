
import os
import json 
from pathlib import Path

from groq import Groq

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOTENV_FILE = PROJECT_ROOT / ".env"

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv(dotenv_path=DOTENV_FILE)
elif DOTENV_FILE.is_file():
    # Keep startup functional in environments where python-dotenv has not
    # been installed; use python-dotenv automatically whenever available.
    for line in DOTENV_FILE.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            name, value = stripped.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


class GroqConfigurationError(RuntimeError):
    """Raised when an AI feature is requested without a configured key."""


def is_groq_configured():
    return bool(os.getenv("GROQ_API_KEY"))


def _get_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise GroqConfigurationError(
            "Groq AI is not configured. Set GROQ_API_KEY in the project-root .env file."
        )
    return Groq(api_key=api_key)

MODEL_NAME = "openai/gpt-oss-20b"


SYSTEM_INSTRUCTION = """
You are an assistant for an experimental IPR trademark
similarity decision-support system.

Explain the supplied analyzer results clearly.

Cover:
1. Overall assessment.
2. Trademark name similarity.
3. Goods/services similarity.
4. Nice Class matching.
5. ML-predicted risk and confidence, if provided.
6. Important similar marks and practical next steps.

Use only the supplied data. Do not invent registration
details or claim that a mark is legally safe or infringing.
Explain that this is a research prototype, not legal advice.

Use these headings:
## Overall Assessment
## Why This Result
## Important Similar Matches
## What the User Should Consider
## Disclaimer
"""


def generate_trademark_analysis(
    trademark_name,
    description,
    nice_class,
    analyzer_results
):
    if hasattr(analyzer_results, "to_dict"):
        records = analyzer_results.to_dict(orient="records")
    else:
        records = analyzer_results

    # Send only the top 20 results to the LLM.
    # Send only essential fields from the top 8 matches.
    allowed_fields = [
        "name_processed",
        "status",
        "nice_class_processed",
        "goods_services_processed",
        "name_similarity",
        "service_similarity",
        "class_match",
        "combined_score",
        "risk_label",
        "ml_confidence",
    ]

    compact_records = []

    for record in records[:8]:
        compact = {
            key: record[key]
            for key in allowed_fields
            if key in record
        }

        if "goods_services_processed" in compact:
            compact["goods_services_processed"] = str(
                compact["goods_services_processed"]
            )[:350]

        compact_records.append(compact)

    payload = {
        "proposed_trademark": trademark_name,
        "goods_services_description": description,
        "nice_class": nice_class,
        "similar_trademarks": compact_records
    }

    response = _get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_INSTRUCTION
            },
            {
                "role": "user",
                "content": (
                    "Analyze these trademark results:\n"
                    + json.dumps(payload, indent=2, default=str)
                )
            }
        ],
        temperature=0.2,
        max_completion_tokens=2500
    )

    result = response.choices[0].message.content

    if not result or not result.strip():
        raise RuntimeError("Groq returned an empty response.")

    return result.strip()


if __name__ == "__main__":
    print("Groq LLM connection test")

    answer = _get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": (
                    "Reply with: Groq connection successful."
                )
            }
        ],
        max_completion_tokens=100
    )

    print(answer.choices[0].message.content)


def generate_alternative_names(
    trademark_name,
    description,
    nice_class,
    count=5
):
    """Generate alternative trademark names using Groq."""

    prompt = f"""
Proposed trademark: {trademark_name}
Goods/services: {description}
Nice Class: {nice_class}

Generate exactly {count} distinctive alternative brand names.

Requirements:
- Preserve the general branding idea.
- Prefer genuinely distinctive names over minor spelling changes.
- Do not claim any name is legally safe or available.
- Return valid JSON only, in this format:
{{
  "alternatives": [
    {{
      "name": "ExampleName",
      "reason": "Brief reason for suggesting this name"
    }}
  ]
}}
"""

    response = _get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "Generate distinctive brand-name alternatives. "
                    "Return valid JSON only. Never claim legal clearance."
                )
            },
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        max_completion_tokens=800
    )

    content = response.choices[0].message.content

    if not content:
        raise RuntimeError("Groq returned an empty response.")

    # Extract JSON if the response includes Markdown fences.
    import re

    match = re.search(r"\{.*\}", content, re.DOTALL)

    if not match:
        raise ValueError("Groq did not return valid JSON.")

    data = json.loads(match.group(0))
    alternatives = data.get("alternatives", [])

    if not isinstance(alternatives, list):
        raise ValueError("Invalid alternative-name response format.")

    cleaned = []
    seen = {trademark_name.strip().casefold()}

    for item in alternatives:
        if not isinstance(item, dict):
            continue

        name = str(item.get("name", "")).strip()
        reason = str(item.get("reason", "")).strip()

        if name and name.casefold() not in seen:
            seen.add(name.casefold())
            cleaned.append({
                "name": name,
                "reason": reason
            })

        if len(cleaned) == count:
            break

    if not cleaned:
        raise ValueError("No usable alternative names were generated.")

    return cleaned
