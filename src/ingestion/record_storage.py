
import json
from pathlib import Path
from typing import Any


def save_records_jsonl(
    records: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Save structured document records as JSON Lines."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    return path


def load_records_jsonl(
    input_path: str | Path,
) -> list[dict[str, Any]]:
    """Load structured records from a JSONL file."""
    path = Path(input_path)

    if not path.is_file():
        raise FileNotFoundError(f"Records file not found: {path}")

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} in {path}"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object on line {line_number}"
                )

            records.append(record)

    return records
