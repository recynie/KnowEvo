from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def _mutation_items(mutations: Any) -> list[dict[str, Any]]:
    if isinstance(mutations, dict):
        mutations = mutations.get("mutations", [])
    if not isinstance(mutations, list):
        return []
    return [item for item in mutations if isinstance(item, dict)]


def _clone_mutation_with_parameters(mut: dict[str, Any], parameters: dict[str, Any]) -> dict[str, Any]:
    cloned = {key: value for key, value in mut.items() if key != "parameters"}
    cloned["parameters"] = parameters
    return cloned


def apply_mutations(sequence: str, mutations: Any) -> dict[str, Any]:
    mutation_items = _mutation_items(mutations)
    err_info: list[str] = []
    warning_info: list[str] = []
    applied_json: list[dict[str, Any]] = []
    if not mutation_items:
        return {
            "modified_seq": sequence,
            "err_info": err_info,
            "warning_info": warning_info,
            "applied_json": applied_json,
        }

    seq_list: list[str | None] = list(sequence)
    substitutions = [item for item in mutation_items if item.get("type") == "SUB"]
    deletions = [item for item in mutation_items if item.get("type") == "DEL"]
    insertions = [item for item in mutation_items if item.get("type") == "INS"]

    for mut in substitutions:
        params = mut.get("parameters") or {}
        try:
            pos = int(params["pos"]) - 1
            from_aa = str(params["from"])
            to_aa = str(params["to"])
        except Exception as exc:
            err_info.append(f"invalid substitution payload: {exc}")
            continue
        try:
            if seq_list[pos] == from_aa:
                seq_list[pos] = to_aa
                applied_json.append(
                    _clone_mutation_with_parameters(
                        mut,
                        {"pos": pos + 1, "from": from_aa, "to": to_aa},
                    )
                )
            elif pos > 0 and seq_list[pos - 1] == from_aa:
                warning_info.append(f"redirecting substitution at {pos + 1} to {pos}")
                seq_list[pos - 1] = to_aa
                applied_json.append(
                    _clone_mutation_with_parameters(
                        mut,
                        {"pos": pos, "from": from_aa, "to": to_aa},
                    )
                )
            elif pos < len(seq_list) - 1 and seq_list[pos + 1] == from_aa:
                warning_info.append(f"redirecting substitution at {pos + 1} to {pos + 2}")
                seq_list[pos + 1] = to_aa
                applied_json.append(
                    _clone_mutation_with_parameters(
                        mut,
                        {"pos": pos + 2, "from": from_aa, "to": to_aa},
                    )
                )
            else:
                found = seq_list[pos] if 0 <= pos < len(seq_list) else "<out-of-range>"
                err_info.append(f"invalid substitution {from_aa}->{to_aa} at {pos + 1}; found {found}")
        except IndexError as exc:
            err_info.append(f"substitution index out of range: {exc}")

    for mut in deletions:
        params = mut.get("parameters") or {}
        try:
            start = int(params["start"]) - 1
            end = int(params["end"]) - 1
        except Exception as exc:
            err_info.append(f"invalid deletion payload: {exc}")
            continue
        if start > end:
            start, end = end, start
        for index in range(start, end + 1):
            if 0 <= index < len(seq_list):
                seq_list[index] = None
            else:
                err_info.append(f"deletion index {index + 1} out of range")
        applied_json.append(
            _clone_mutation_with_parameters(mut, {"start": start + 1, "end": end + 1})
        )

    insertions.sort(
        key=lambda item: int((item.get("parameters") or {}).get("pos", 0)),
        reverse=True,
    )
    for mut in insertions:
        params = mut.get("parameters") or {}
        try:
            pos = int(params["pos"])
            seq_to_insert = str(params["seq"])
        except Exception as exc:
            err_info.append(f"invalid insertion payload: {exc}")
            continue
        if not seq_list:
            seq_list.append(seq_to_insert)
            applied_json.append(_clone_mutation_with_parameters(mut, {"pos": 0, "seq": seq_to_insert}))
        elif pos == 0:
            seq_list[0] = seq_to_insert + (seq_list[0] or "")
            applied_json.append(_clone_mutation_with_parameters(mut, {"pos": 0, "seq": seq_to_insert}))
        elif 1 <= pos <= len(seq_list):
            target_idx = pos - 1
            seq_list[target_idx] = seq_to_insert + (seq_list[target_idx] or "")
            applied_json.append(_clone_mutation_with_parameters(mut, {"pos": pos, "seq": seq_to_insert}))
        elif pos == len(seq_list) + 1:
            warning_info.append(f"redirecting insertion at {pos} to {len(seq_list)}")
            target_idx = len(seq_list) - 1
            seq_list[target_idx] = seq_to_insert + (seq_list[target_idx] or "")
            applied_json.append(
                _clone_mutation_with_parameters(mut, {"pos": len(seq_list), "seq": seq_to_insert})
            )
        else:
            err_info.append(f"insertion position {pos} out of range [0, {len(seq_list) + 1}]")

    modified_seq = "".join(item for item in seq_list if item is not None)
    if modified_seq == sequence:
        warning_info.append("sequence did not change")
    if err_info or warning_info:
        logger.warning("; ".join(err_info + warning_info))
    return {
        "modified_seq": modified_seq,
        "err_info": err_info,
        "warning_info": warning_info,
        "applied_json": applied_json,
    }
