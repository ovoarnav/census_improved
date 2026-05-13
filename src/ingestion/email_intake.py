from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, List, Literal, Optional, cast

from openai import OpenAI
from pydantic import BaseModel, Field

from src.ingestion.models import ReferralDocumentBundle, SourceDocument


DocumentType = Literal[
    "email_body",
    "face_sheet",
    "discharge_summary",
    "payer_auth_note",
    "mar",
    "therapy_note",
    "wound_note",
    "respiratory_note",
    "infection_control_note",
    "behavioral_note",
    "family_note",
    "transfer_note",
    "unknown_attachment",
]


class LLMSourceDocument(BaseModel):
    source_doc_id: str
    document_type: DocumentType
    source_name: str
    captured_at: Optional[str] = None
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str


class LLMEmailReferralBundle(BaseModel):
    referral_id: str
    source: Optional[str] = None
    channel: Literal["Email"] = "Email"
    received_at: Optional[str] = None
    target_facility_id: Optional[str] = None
    source_documents: List[LLMSourceDocument]
    warnings: List[str] = Field(default_factory=list)


EMAIL_INTAKE_SYSTEM_PROMPT = """
You are an intake normalization assistant for CensusFlow AI.

Your job is to convert an inbound referral email TXT into a structured referral document bundle.

You do NOT decide whether the referral should be accepted.
You do NOT score the referral.
You do NOT summarize clinical risk.
You ONLY normalize the email into source documents.

Rules:
- Preserve source text exactly whenever possible.
- Do not invent patient facts.
- Do not invent referral fields.
- If a field is absent, use null.
- Classify document blocks into document_type.
- Each source document text should be copied from the email, not rewritten.
- Use email headers when available.
- If Referral ID is missing, create one starting with REF-EMAIL.
- If target facility is missing, use the provided default target facility.
- Put uncertainty or missing pieces in warnings.
""".strip()


def build_email_intake_prompt(
    raw_email_text: str,
    default_target_facility_id: str,
) -> str:
    return f"""
Convert the following inbound referral email TXT into a referral document bundle.

Default target facility ID:
{default_target_facility_id}

Document type options:
- email_body
- face_sheet
- discharge_summary
- payer_auth_note
- mar
- therapy_note
- wound_note
- respiratory_note
- infection_control_note
- behavioral_note
- family_note
- transfer_note
- unknown_attachment

Important:
- Keep source_documents[].text as exact copied text from the email whenever possible.
- Do not make admissions recommendations.
- Do not create ReferralExtract here.
- This stage only prepares the raw bundle for later extraction and scoring.

EMAIL TXT:
---
{raw_email_text}
---
""".strip()


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def safe_referral_id() -> str:
    return "REF-EMAIL-" + datetime.utcnow().strftime("%Y%m%d%H%M%S")


def extract_referral_id_fallback(raw_email_text: str) -> Optional[str]:
    patterns = [
        r"Referral ID:\s*([^\n]+)",
        r"Referral:\s*([^\n]+)",
        r"Subject:.*?(REF-[0-9A-Za-z_-]+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, raw_email_text, flags=re.IGNORECASE)
        if match:
            value = match.group(1).strip()
            if value:
                return value

    return None


def text_appears_in_email(document_text: str, raw_email_text: str) -> bool:
    doc = normalize_newlines(document_text).strip()
    raw = normalize_newlines(raw_email_text)

    if not doc:
        return False

    return doc in raw


def make_source_doc_id(referral_id: str, index: int) -> str:
    return f"{referral_id}-{index:02d}"


def repair_source_doc_ids(bundle: LLMEmailReferralBundle) -> LLMEmailReferralBundle:
    referral_id = bundle.referral_id or safe_referral_id()

    repaired_docs: List[LLMSourceDocument] = []

    for index, doc in enumerate(bundle.source_documents, start=1):
        expected_prefix = f"{referral_id}-"
        source_doc_id = doc.source_doc_id

        if not source_doc_id or not source_doc_id.startswith(expected_prefix):
            source_doc_id = make_source_doc_id(referral_id, index)

        repaired_docs.append(
            doc.model_copy(update={"source_doc_id": source_doc_id})
        )

    return bundle.model_copy(
        update={
            "referral_id": referral_id,
            "source_documents": repaired_docs,
        }
    )


def validate_llm_bundle_against_email(
    bundle: LLMEmailReferralBundle,
    raw_email_text: str,
) -> LLMEmailReferralBundle:
    warnings = list(bundle.warnings)

    if not bundle.source_documents:
        warnings.append("LLM returned no source documents.")

    for doc in bundle.source_documents:
        if not text_appears_in_email(doc.text, raw_email_text):
            warnings.append(
                f"Source document {doc.source_doc_id} text was not an exact substring of the email."
            )

    return bundle.model_copy(update={"warnings": warnings})


def convert_llm_bundle_to_repo_bundle(
    llm_bundle: LLMEmailReferralBundle,
    raw_email_text: str,
    model_name: str,
) -> ReferralDocumentBundle:
    source_documents: List[SourceDocument] = []

    for doc in llm_bundle.source_documents:
        source_documents.append(
            SourceDocument(
                source_doc_id=doc.source_doc_id,
                document_type=doc.document_type,
                source_name=doc.source_name,
                captured_at=doc.captured_at or llm_bundle.received_at,
                text=doc.text,
                metadata={
                    "intake_channel": "uploaded_email_txt",
                    "normalization_model": model_name,
                    "document_classification_confidence": doc.confidence,
                    "document_classification_rationale": doc.rationale,
                    "text_exactly_found_in_email": text_appears_in_email(
                        doc.text,
                        raw_email_text,
                    ),
                },
            )
        )

    return ReferralDocumentBundle(
        referral_id=llm_bundle.referral_id,
        source=llm_bundle.source,
        channel="Email",
        received_at=llm_bundle.received_at,
        target_facility_id=llm_bundle.target_facility_id,
        source_documents=source_documents,
        metadata={
            "intake_type": "email_txt_upload",
            "normalization_mode": "llm_native",
            "normalization_model": model_name,
            "warnings": llm_bundle.warnings,
        },
    )


def email_text_to_referral_bundle_llm(
    raw_email_text: str,
    default_target_facility_id: str = "GV-SNF-001",
    model: Optional[str] = None,
) -> ReferralDocumentBundle:
    if not raw_email_text or not raw_email_text.strip():
        raise ValueError("Email text is empty.")

    model_name = model or os.environ.get("CENSUSFLOW_INTAKE_MODEL", "gpt-5-mini")

    client = OpenAI()

    messages = cast(
        Any,
        [
            {
                "role": "system",
                "content": EMAIL_INTAKE_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": build_email_intake_prompt(
                    raw_email_text=raw_email_text,
                    default_target_facility_id=default_target_facility_id,
                ),
            },
        ],
    )

    response = client.responses.parse(
        model=model_name,
        input=messages,
        text_format=LLMEmailReferralBundle,
    )

    llm_bundle = response.output_parsed

    if llm_bundle is None:
        raise ValueError("LLM returned no parsed referral bundle.")

    if not llm_bundle.referral_id:
        fallback_id = extract_referral_id_fallback(raw_email_text) or safe_referral_id()
        llm_bundle = llm_bundle.model_copy(update={"referral_id": fallback_id})

    if not llm_bundle.target_facility_id:
        llm_bundle = llm_bundle.model_copy(
            update={"target_facility_id": default_target_facility_id}
        )

    llm_bundle = repair_source_doc_ids(llm_bundle)
    llm_bundle = validate_llm_bundle_against_email(
        bundle=llm_bundle,
        raw_email_text=raw_email_text,
    )

    return convert_llm_bundle_to_repo_bundle(
        llm_bundle=llm_bundle,
        raw_email_text=raw_email_text,
        model_name=model_name,
    )


def referral_bundle_to_json(bundle: ReferralDocumentBundle) -> str:
    return json.dumps(
        bundle.model_dump(mode="json"),
        indent=2,
        ensure_ascii=False,
    )


def save_referral_bundle_json(
    bundle: ReferralDocumentBundle,
    output_dir: str | Path,
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    file_path = output_path / f"{bundle.referral_id}.json"
    file_path.write_text(referral_bundle_to_json(bundle), encoding="utf-8")

    return file_path


def email_txt_file_to_bundle_json_llm(
    input_path: str | Path,
    output_dir: str | Path,
    default_target_facility_id: str = "GV-SNF-001",
    model: Optional[str] = None,
) -> Path:
    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Email txt file not found: {input_path}")

    raw_email_text = input_path.read_text(encoding="utf-8")

    bundle = email_text_to_referral_bundle_llm(
        raw_email_text=raw_email_text,
        default_target_facility_id=default_target_facility_id,
        model=model,
    )

    return save_referral_bundle_json(
        bundle=bundle,
        output_dir=output_dir,
    )