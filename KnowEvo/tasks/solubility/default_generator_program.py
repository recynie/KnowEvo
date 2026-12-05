"""Default deterministic mutation generator for solubility bootstrap mode."""

from __future__ import annotations


_HYDROPHOBIC_RESIDUES = frozenset("AVILMFWYC")
_AROMATIC_RESIDUES = frozenset("FWYH")
_CHARGED_RESIDUES = frozenset("DEKR")
_LOW_COMPLEXITY_RESIDUES = frozenset("GSPNQDEK")
_HYDROPHOBIC_RELIEF_MAP = {
    "A": "T",
    "V": "T",
    "I": "N",
    "L": "Q",
    "M": "Q",
    "F": "Y",
    "W": "Y",
    "Y": "H",
    "C": "S",
}
_CHARGE_REDISTRIBUTION_MAP = {
    "A": "K",
    "V": "E",
    "I": "E",
    "L": "K",
    "M": "Q",
    "F": "E",
    "W": "K",
    "Y": "Q",
    "C": "D",
    "N": "K",
    "Q": "E",
    "S": "K",
    "T": "E",
}
_AROMATIC_RELIEF_MAP = {
    "F": "Y",
    "W": "Y",
    "Y": "H",
    "H": "Q",
}


def _allowed_mutation_types(constraints: dict) -> set[str]:
    raw_items = constraints.get("allowed_mutation_types") or ["SUB"]
    return {str(item).strip().upper() for item in raw_items if str(item).strip()}


def _failed_positions(history: list[dict]) -> set[int]:
    failed = set()
    for item in history:
        evaluation = item.get("evaluation") or {}
        if isinstance(evaluation, dict) and evaluation:
            if evaluation.get("valid") is False:
                continue
            if bool(evaluation.get("valid")) and bool(evaluation.get("success")):
                continue
            if evaluation.get("valid") is False or "success" in evaluation:
                pass
            else:
                continue
        else:
            task_evaluation = item.get("task_evaluation") or {}
            if isinstance(task_evaluation, dict) and task_evaluation:
                if task_evaluation.get("valid") is False:
                    continue
                if bool(task_evaluation.get("valid")) and bool(task_evaluation.get("success")):
                    continue
                if task_evaluation.get("valid") is False or "success" in task_evaluation:
                    pass
                else:
                    continue
            else:
                reward_result = item.get("reward_result") or {}
                if isinstance(reward_result, dict) and reward_result:
                    if reward_result.get("valid") is False:
                        continue
                    if bool(reward_result.get("valid")) and bool(reward_result.get("is_improved")):
                        continue
                    if reward_result.get("valid") is False or "is_improved" in reward_result:
                        pass
                    else:
                        continue
                else:
                    results = item.get("stability_results") or {}
                    ddg = results.get("ddg")
                    if ddg is None or ddg < 0:
                        continue
        for mutation in item.get("applied_mutations") or item.get("proposed_mutations") or []:
            params = mutation.get("parameters", {})
            mutation_type = str(mutation.get("type") or "").upper()
            if mutation_type == "SUB" and "pos" in params:
                failed.add(int(params["pos"]))
            if mutation_type == "DEL":
                for position in range(int(params.get("start", 0)), int(params.get("end", 0)) + 1):
                    failed.add(position)
    return failed


def _protected_positions(constraints: dict, history: list[dict]) -> set[int]:
    return {int(pos) for pos in constraints.get("protected_positions", [])} | _failed_positions(history)


def _window(sequence: str, position: int, radius: int = 3) -> str:
    center = position - 1
    start = max(0, center - radius)
    end = min(len(sequence), center + radius + 1)
    return sequence[start:end]


def _select_diverse_candidates(candidates: list[dict], max_mutations: int, min_gap: int = 3) -> list[dict]:
    selected: list[dict] = []
    used_families: set[str] = set()
    for candidate in sorted(candidates, key=lambda item: (item["score"], -int(item.get("position", 0))), reverse=True):
        position = int(candidate.get("position", candidate.get("start", 0)) or 0)
        if any(abs(position - int(item.get("position", item.get("start", 0)) or 0)) < min_gap for item in selected):
            continue
        family = str(candidate.get("family") or "")
        if family in used_families and len(selected) < max_mutations - 1:
            continue
        selected.append(candidate)
        if family:
            used_families.add(family)
        if len(selected) >= max(1, int(max_mutations)):
            break
    return selected


def _hydrophobic_patch_candidates(sequence: str, constraints: dict, history: list[dict]) -> list[dict]:
    if "SUB" not in _allowed_mutation_types(constraints):
        return []
    protected = _protected_positions(constraints, history)
    candidates: list[dict] = []
    for position, residue in enumerate(sequence, start=1):
        if residue not in _HYDROPHOBIC_RELIEF_MAP or position in protected:
            continue
        local = _window(sequence, position)
        hydrophobic_count = sum(1 for aa in local if aa in _HYDROPHOBIC_RESIDUES)
        aromatic_count = sum(1 for aa in local if aa in _AROMATIC_RESIDUES)
        score = 0.35 + 0.28 * min(hydrophobic_count, 6) + 0.1 * min(aromatic_count, 3)
        candidates.append(
            {
                "type": "SUB",
                "family": "hydrophobic_patch_relief",
                "position": position,
                "from": residue,
                "to": _HYDROPHOBIC_RELIEF_MAP[residue],
                "score": round(score, 4),
            }
        )
    return candidates


def _charge_redistribution_candidates(sequence: str, constraints: dict, history: list[dict]) -> list[dict]:
    if "SUB" not in _allowed_mutation_types(constraints):
        return []
    protected = _protected_positions(constraints, history)
    candidates: list[dict] = []
    for position, residue in enumerate(sequence, start=1):
        if residue not in _CHARGE_REDISTRIBUTION_MAP or position in protected:
            continue
        local = _window(sequence, position)
        hydrophobic_count = sum(1 for aa in local if aa in _HYDROPHOBIC_RESIDUES)
        charged_count = sum(1 for aa in local if aa in _CHARGED_RESIDUES)
        if hydrophobic_count < 2 and charged_count >= 2:
            continue
        score = 0.25 + 0.18 * min(hydrophobic_count, 5)
        if charged_count == 0:
            score += 0.3
        candidates.append(
            {
                "type": "SUB",
                "family": "charge_redistribution",
                "position": position,
                "from": residue,
                "to": _CHARGE_REDISTRIBUTION_MAP[residue],
                "score": round(score, 4),
            }
        )
    return candidates


def _aromatic_patch_candidates(sequence: str, constraints: dict, history: list[dict]) -> list[dict]:
    if "SUB" not in _allowed_mutation_types(constraints):
        return []
    protected = _protected_positions(constraints, history)
    candidates: list[dict] = []
    for position, residue in enumerate(sequence, start=1):
        if residue not in _AROMATIC_RELIEF_MAP or position in protected:
            continue
        local = _window(sequence, position, radius=2)
        aromatic_count = sum(1 for aa in local if aa in _AROMATIC_RESIDUES)
        if aromatic_count < 2:
            continue
        score = 0.45 + 0.32 * min(aromatic_count, 4)
        candidates.append(
            {
                "type": "SUB",
                "family": "aromatic_patch_breakup",
                "position": position,
                "from": residue,
                "to": _AROMATIC_RELIEF_MAP[residue],
                "score": round(score, 4),
            }
        )
    return candidates


def _tail_edit_candidates(sequence: str, constraints: dict, history: list[dict]) -> list[dict]:
    allowed_types = _allowed_mutation_types(constraints)
    protected = _protected_positions(constraints, history)
    candidates: list[dict] = []
    if len(sequence) < 4:
        return candidates
    tail_start = max(1, len(sequence) - 3)
    tail_segment = sequence[tail_start - 1 :]
    low_complexity_count = sum(1 for aa in tail_segment if aa in _LOW_COMPLEXITY_RESIDUES)
    hydrophobic_count = sum(1 for aa in tail_segment if aa in _HYDROPHOBIC_RESIDUES)
    if low_complexity_count < 2 and hydrophobic_count < 3:
        return candidates
    score = 0.55 + 0.1 * low_complexity_count + 0.18 * hydrophobic_count
    delete_position = len(sequence)
    if "DEL" in allowed_types and delete_position not in protected:
        candidates.append(
            {
                "type": "DEL",
                "family": "tail_low_complexity_editor",
                "position": delete_position,
                "start": delete_position,
                "end": delete_position,
                "score": round(score + 0.2, 4),
            }
        )
    if "INS" in allowed_types and delete_position not in protected:
        candidates.append(
            {
                "type": "INS",
                "family": "tail_low_complexity_editor",
                "position": delete_position,
                "seq": "D",
                "score": round(score, 4),
            }
        )
    if "SUB" in allowed_types and delete_position not in protected:
        residue = sequence[delete_position - 1]
        replacement = _HYDROPHOBIC_RELIEF_MAP.get(residue) or _CHARGE_REDISTRIBUTION_MAP.get(residue) or "S"
        candidates.append(
            {
                "type": "SUB",
                "family": "tail_low_complexity_editor",
                "position": delete_position,
                "from": residue,
                "to": replacement,
                "score": round(score - 0.1, 4),
            }
        )
    return candidates


def _candidate_to_mutation(candidate: dict) -> dict:
    mutation_type = str(candidate["type"]).upper()
    if mutation_type == "SUB":
        return {
            "type": "SUB",
            "parameters": {
                "pos": candidate["position"],
                "from": candidate["from"],
                "to": candidate["to"],
            },
        }
    if mutation_type == "DEL":
        return {
            "type": "DEL",
            "parameters": {
                "start": candidate["start"],
                "end": candidate["end"],
            },
        }
    if mutation_type == "INS":
        return {
            "type": "INS",
            "parameters": {
                "pos": candidate["position"],
                "seq": candidate["seq"],
            },
        }
    raise ValueError(f"Unsupported candidate mutation type {mutation_type!r}")


def generate_mutations(input_data: dict) -> dict:
    sequence = str(input_data.get("sequence", "") or "").strip().upper()
    constraints = input_data.get("constraints") or {}
    history = input_data.get("history") or []
    max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))

    tail_candidates = _tail_edit_candidates(sequence, constraints, history)
    if tail_candidates and "SUB" not in _allowed_mutation_types(constraints):
        chosen = tail_candidates[:1]
        return {
            "mutations": [_candidate_to_mutation(item) for item in chosen],
            "notes": "Selected a terminal edit to relieve low-complexity or hydrophobic tail liabilities.",
            "metadata": {
                "selection_mode": "tail_low_complexity_editor",
                "candidate_positions": len(tail_candidates),
            },
        }

    combined = [
        *(_hydrophobic_patch_candidates(sequence, constraints, history)[:8]),
        *(_charge_redistribution_candidates(sequence, constraints, history)[:8]),
        *(_aromatic_patch_candidates(sequence, constraints, history)[:5]),
        *(tail_candidates[:1] if tail_candidates else []),
    ]
    selected = _select_diverse_candidates(combined, max_mutations=max_mutations)

    if not selected:
        return {
            "mutations": [],
            "notes": "No task-fit solubility mutations remain after filtering.",
            "metadata": {
                "candidate_positions": 0,
                "selection_mode": "solubility_multi_family_bootstrap",
            },
        }

    return {
        "mutations": [_candidate_to_mutation(item) for item in selected],
        "notes": "Selected distributed solubility bootstrap edits across hydrophobic, charge, aromatic, and terminal risk families.",
        "metadata": {
            "candidate_positions": len(combined),
            "selection_mode": "solubility_multi_family_bootstrap",
            "selected_positions": [int(item.get("position", item.get("start", 0)) or 0) for item in selected],
            "selected_families": [str(item.get("family") or "") for item in selected],
        },
    }
