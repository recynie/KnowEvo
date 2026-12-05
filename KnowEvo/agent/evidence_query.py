from __future__ import annotations

import argparse
import json
from pathlib import Path


def query(workspace: Path, case_id: str | None, field: str | None):
    index = json.loads((workspace / "evidence/case_index.json").read_text(encoding="utf-8"))
    if case_id is None:
        if field:
            raise ValueError("--field requires --case")
        return index["cases"]
    for case in index["cases"]:
        if case["case_id"] == case_id:
            path = (workspace / case["detail_path"]).resolve()
            if not path.is_relative_to((workspace / "evidence/details").resolve()):
                raise ValueError("Invalid case detail path")
            value = json.loads(path.read_text(encoding="utf-8"))
            for key in field.split(".") if field else ():
                value = value[int(key)] if isinstance(value, list) else value[key]
            return value
    raise ValueError(f"Unknown case ID: {case_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="List case IDs or read a value from one stored case.")
    parser.add_argument("--case", help="case_id in the index")
    parser.add_argument("--field", help="Dotted JSON path in the case, including array indices")
    args = parser.parse_args()
    try:
        value = query(Path(__file__).resolve().parents[1], args.case, args.field)
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
