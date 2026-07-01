"""
Document classification + structured field extraction.

We don't train a custom classifier — for an entry-level project, using an LLM
in JSON mode to both classify the document type and pull out a type-specific
schema is the pragmatic, defensible choice. It's worth being able to explain
the tradeoff in an interview: this is fast to build and handles many document
styles, but it's slower and costs more per document than a fine-tuned model
(e.g. LayoutLMv3) would be at high volume.
"""

import json
import logging

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

logger = logging.getLogger("document-saas.extraction")

# Schemas describe the fields we ask the model to look for per document type.
# "other" is the fallback bucket for anything that doesn't clearly match.
SCHEMAS = {
    "invoice": {
        "invoice_number": "string or null",
        "invoice_date": "string (ISO date if possible) or null",
        "vendor_name": "string or null",
        "customer_name": "string or null",
        "line_items": "array of {description, quantity, unit_price, amount}",
        "subtotal": "number or null",
        "tax": "number or null",
        "total": "number or null",
        "currency": "string (e.g. USD, INR) or null",
    },
    "resume": {
        "full_name": "string or null",
        "email": "string or null",
        "phone": "string or null",
        "skills": "array of strings",
        "work_experience": "array of {company, title, duration}",
        "education": "array of {institution, degree, year}",
    },
    "id_card": {
        "full_name": "string or null",
        "id_number": "string or null",
        "date_of_birth": "string or null",
        "nationality": "string or null",
        "issue_date": "string or null",
        "expiry_date": "string or null",
        "issuing_authority": "string or null",
    },
    "receipt": {
        "merchant_name": "string or null",
        "transaction_date": "string or null",
        "items": "array of {description, quantity, price}",
        "total": "number or null",
        "payment_method": "string or null",
    },
    "contract": {
        "parties": "array of strings",
        "effective_date": "string or null",
        "term_length": "string or null",
        "key_clauses": "array of short strings summarizing major clauses",
    },
    "other": {
        "summary": "2-3 sentence plain-language summary of the document",
        "key_entities": "array of important names, dates, or numbers found",
    },
}

DOC_TYPES = list(SCHEMAS.keys())

CLASSIFY_AND_EXTRACT_PROMPT = """You are a document understanding system. You will be given
the raw (possibly OCR'd, possibly noisy) text of a document. Do two things:

1. Classify it as exactly one of: {doc_types}
2. Extract fields matching the schema for that type, using the field list below.
   If a field isn't present in the text, use null (or an empty array for list fields).
   Do not invent values that aren't supported by the text.

Schemas (use only the schema for the type you picked):
{schemas}

Respond with ONLY a JSON object, no markdown fences, no commentary, in this exact shape:
{{"document_type": "<one of {doc_types}>", "fields": {{...matching that type's schema...}}}}
"""


def classify_and_extract(full_text: str) -> dict:
    """
    Returns {"document_type": str, "fields": dict}.
    Falls back to {"document_type": "other", "fields": {"summary": "...", "key_entities": []}}
    if the model output can't be parsed, so the app never hard-fails on this step.
    """
    # Truncate extremely long documents to keep cost/latency bounded for this demo.
    text_for_prompt = full_text[:12000]

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    system = CLASSIFY_AND_EXTRACT_PROMPT.format(
        doc_types=", ".join(DOC_TYPES),
        schemas=json.dumps(SCHEMAS, indent=2),
    )

    try:
        response = llm.invoke([
            SystemMessage(content=system),
            HumanMessage(content=text_for_prompt),
        ])
        raw = response.content.strip()
        # Strip accidental markdown fences if the model adds them anyway.
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.lower().startswith("json"):
                raw = raw[4:]

        parsed = json.loads(raw)
        if parsed.get("document_type") not in DOC_TYPES:
            logger.warning(f"LLM returned unrecognized document_type '{parsed.get('document_type')}', coercing to 'other'")
            parsed["document_type"] = "other"
            parsed["fields"] = {
                "summary": "Document type wasn't recognized; treated as generic.",
                "key_entities": [],
            }
        if "fields" not in parsed or not isinstance(parsed["fields"], dict):
            parsed["fields"] = {}
        return parsed

    except Exception as e:
        logger.warning(f"classify_and_extract failed, falling back to 'other': {e}")
        return {
            "document_type": "other",
            "fields": {
                "summary": "Automatic extraction failed; the document is still searchable via chat.",
                "key_entities": [],
            },
        }
