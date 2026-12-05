from __future__ import annotations

import argparse
import json
from pathlib import Path

from KnowEvo.pl.code_block_runtime import inspect_strategy_block_source, validate_block_trajectory_contract
from KnowEvo.pl.revision_task_contract import inspect_block_runtime_contract_source


def check(block_path: Path, contract: dict) -> dict:
    source = block_path.read_text(encoding="utf-8")
    result = inspect_block_runtime_contract_source(source)
    if not result["ok"]:
        return result
    block = inspect_strategy_block_source(source, block_id=0, block_nid="self_check")
    if block.class_name != contract["expected_class_name"]:
        raise ValueError(f"Expected {contract['expected_class_name']}, got {block.class_name}")
    return validate_block_trajectory_contract(block, validation_cases=contract["self_check_cases"])


def main() -> int:
    from runtime_contract import RUNTIME_CONTRACT

    parser = argparse.ArgumentParser()
    parser.add_argument("--block", type=Path, default=Path(RUNTIME_CONTRACT["output_file"]))
    path = parser.parse_args().block
    try:
        result = check(path, RUNTIME_CONTRACT)
    except Exception as exc:
        result = {"ok": False, "issues": [f"{type(exc).__name__}: {exc}"]}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
