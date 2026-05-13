from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion.email_intake import email_txt_file_to_bundle_json_llm


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert referral email .txt files into ReferralDocumentBundle JSON using an LLM."
    )

    parser.add_argument(
        "input",
        help="Path to one email .txt file or a directory containing .txt files.",
    )

    parser.add_argument(
        "--output-dir",
        default="data/referrals/document_bundles",
        help="Directory where generated referral bundle JSON files should be saved.",
    )

    parser.add_argument(
        "--default-target-facility-id",
        default="GV-SNF-001",
        help="Fallback target facility ID if the email does not include one.",
    )

    parser.add_argument(
        "--model",
        default=None,
        help="Optional OpenAI model override. Defaults to CENSUSFLOW_INTAKE_MODEL or gpt-5-mini.",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    if input_path.is_file():
        generated = email_txt_file_to_bundle_json_llm(
            input_path=input_path,
            output_dir=output_dir,
            default_target_facility_id=args.default_target_facility_id,
            model=args.model,
        )

        print(f"Generated: {generated}")
        return

    if input_path.is_dir():
        txt_files = sorted(input_path.glob("*.txt"))

        if not txt_files:
            print(f"No .txt files found in {input_path}")
            return

        for txt_file in txt_files:
            try:
                generated = email_txt_file_to_bundle_json_llm(
                    input_path=txt_file,
                    output_dir=output_dir,
                    default_target_facility_id=args.default_target_facility_id,
                    model=args.model,
                )

                print(f"Generated: {generated}")

            except Exception as exc:
                print(f"Failed: {txt_file} — {exc}")

        return

    raise FileNotFoundError(f"Input path not found: {input_path}")


if __name__ == "__main__":
    main()