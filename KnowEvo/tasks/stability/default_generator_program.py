"""Default deterministic mutation generator for stability bootstrap mode."""

from __future__ import annotations


_HYDROPHOBIC_RESIDUES = frozenset("AVLIMFWYC")
_AROMATIC_RESIDUES = frozenset("FWYH")
_FLEXIBLE_RESIDUES = frozenset("GSPNQDEKRT")
_GLYCINE_RELIEF_MAP = {"G": "A"}
_PROLINE_RELIEF_MAP = {"P": "A"}
_POLAR_SWAP_MAP = {
    "D": "E",
    "E": "Q",
    "N": "D",
    "Q": "E",
    "S": "T",
    "T": "S",
    "K": "R",
    "R": "K",
}
_CORE_PACKING_MAP = {
    "G": "A",
    "A": "V",
    "S": "V",
    "T": "I",
    "N": "L",
    "Q": "L",
    "D": "N",
    "E": "Q",
    "H": "Y",
    "C": "V",
}
_LOOP_SUB_MAP = {
    "G": "A",
    "S": "T",
    "P": "A",
    "N": "D",
    "Q": "E",
    "D": "N",
    "E": "Q",
    "K": "R",
    "R": "K",
    "T": "A",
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
                start = int(params.get("start", 0) or 0)
                end = int(params.get("end", 0) or 0)
                for position in range(start, end + 1):
                    failed.add(position)
            if mutation_type == "INS" and "pos" in params:
                failed.add(int(params["pos"]))
    return failed


def _protected_positions(constraints: dict, history: list[dict]) -> set[int]:
    return {int(pos) for pos in constraints.get("protected_positions", [])} | _failed_positions(history)


def _window(sequence: str, position: int, radius: int = 2) -> str:
    center = position - 1
    start = max(0, center - radius)
    end = min(len(sequence), center + radius + 1)
    return sequence[start:end]


def _terminal_distance(sequence: str, position: int) -> int:
    return min(position - 1, len(sequence) - position)


def _select_diverse_candidates(
    candidates: list[dict],
    max_mutations: int,
    *,
    min_gap: int = 3,
    prefer_family_diversity: bool = True,
) -> list[dict]:
    selected: list[dict] = []
    used_families: set[str] = set()
    for candidate in sorted(candidates, key=lambda item: (item["score"], -int(item.get("position", 0))), reverse=True):
        position = int(candidate.get("position", candidate.get("start", 0)) or 0)
        if any(abs(position - int(item.get("position", item.get("start", 0)) or 0)) < min_gap for item in selected):
            continue
        family = str(candidate.get("family") or "")
        if prefer_family_diversity and family and family in used_families and len(selected) < max_mutations - 1:
            continue
        selected.append(candidate)
        if family:
            used_families.add(family)
        if len(selected) >= max(1, int(max_mutations)):
            break
    return selected


def _glycine_candidates(sequence: str, constraints: dict, history: list[dict]) -> list[dict]:
    if "SUB" not in _allowed_mutation_types(constraints):
        return []
    protected = _protected_positions(constraints, history)
    candidates: list[dict] = []
    for position, residue in enumerate(sequence, start=1):
        if residue not in _GLYCINE_RELIEF_MAP or position in protected:
            continue
        local = _window(sequence, position, radius=2)
        gp_cluster = sum(1 for aa in local if aa in {"G", "P"})
        polar_count = sum(1 for aa in local if aa in "DENQSTKHR")
        hydrophobic_count = sum(1 for aa in local if aa in _HYDROPHOBIC_RESIDUES)
        score = 0.45 + 0.24 * min(gp_cluster, 4) + 0.12 * min(polar_count, 3)
        if hydrophobic_count <= 1:
            score += 0.1
        candidates.append(
            {
                "type": "SUB",
                "family": "glycine_entropy_relief",
                "position": position,
                "from": residue,
                "to": _GLYCINE_RELIEF_MAP[residue],
                "score": round(score, 4),
            }
        )
    return candidates


def _proline_candidates(sequence: str, constraints: dict, history: list[dict]) -> list[dict]:
    if "SUB" not in _allowed_mutation_types(constraints):
        return []
    protected = _protected_positions(constraints, history)
    candidates: list[dict] = []
    for position, residue in enumerate(sequence, start=1):
        if residue not in _PROLINE_RELIEF_MAP or position in protected:
            continue
        local = _window(sequence, position, radius=2)
        pro_cluster = sum(1 for aa in local if aa == "P")
        gp_cluster = sum(1 for aa in local if aa in {"G", "P"})
        hydrophobic_count = sum(1 for aa in local if aa in _HYDROPHOBIC_RESIDUES)
        score = 0.4 + 0.22 * min(gp_cluster, 4)
        if pro_cluster == 1:
            score += 0.3
        if hydrophobic_count <= 2:
            score += 0.1
        candidates.append(
            {
                "type": "SUB",
                "family": "proline_rigidity_relief",
                "position": position,
                "from": residue,
                "to": _PROLINE_RELIEF_MAP[residue],
                "score": round(score, 4),
            }
        )
    return candidates


def _polar_swap_candidates(sequence: str, constraints: dict, history: list[dict]) -> list[dict]:
    if "SUB" not in _allowed_mutation_types(constraints):
        return []
    protected = _protected_positions(constraints, history)
    candidates: list[dict] = []
    for position, residue in enumerate(sequence, start=1):
        if residue not in _POLAR_SWAP_MAP or position in protected:
            continue
        local = _window(sequence, position, radius=3)
        polar_count = sum(1 for aa in local if aa in _POLAR_SWAP_MAP)
        hydrophobic_count = sum(1 for aa in local if aa in _HYDROPHOBIC_RESIDUES)
        if polar_count < 2:
            continue
        score = 0.3 + 0.18 * min(polar_count, 5)
        if hydrophobic_count <= 2:
            score += 0.15
        candidates.append(
            {
                "type": "SUB",
                "family": "polar_acidic_swap",
                "position": position,
                "from": residue,
                "to": _POLAR_SWAP_MAP[residue],
                "score": round(score, 4),
            }
        )
    return candidates


def _core_packing_candidates(sequence: str, constraints: dict, history: list[dict]) -> list[dict]:
    if "SUB" not in _allowed_mutation_types(constraints):
        return []
    protected = _protected_positions(constraints, history)
    candidates: list[dict] = []
    for position, residue in enumerate(sequence, start=1):
        if residue not in _CORE_PACKING_MAP or position in protected:
            continue
        local = _window(sequence, position, radius=3)
        hydrophobic_count = sum(1 for aa in local if aa in _HYDROPHOBIC_RESIDUES)
        aromatic_count = sum(1 for aa in local if aa in _AROMATIC_RESIDUES)
        terminal_distance = _terminal_distance(sequence, position)
        if hydrophobic_count < 3 or terminal_distance <= 2:
            continue
        replacement = _CORE_PACKING_MAP[residue]
        if residue in {"A", "S", "T"} and hydrophobic_count >= 5:
            replacement = "I"
        score = 0.35 + 0.2 * min(hydrophobic_count, 6) + 0.1 * min(aromatic_count, 3)
        candidates.append(
            {
                "type": "SUB",
                "family": "core_packing_rescue",
                "position": position,
                "from": residue,
                "to": replacement,
                "score": round(score, 4),
            }
        )
    return candidates


def _loop_micro_indel_candidates(sequence: str, constraints: dict, history: list[dict]) -> list[dict]:
    allowed_types = _allowed_mutation_types(constraints)
    protected = _protected_positions(constraints, history)
    candidates: list[dict] = []
    for position, residue in enumerate(sequence, start=1):
        terminal_distance = _terminal_distance(sequence, position)
        if position in protected:
            continue
        if residue not in _FLEXIBLE_RESIDUES and terminal_distance > 2:
            continue
        local = _window(sequence, position, radius=2)
        flexible_cluster = sum(1 for aa in local if aa in _FLEXIBLE_RESIDUES)
        if flexible_cluster < 2 and terminal_distance > 2:
            continue
        base_score = 0.25 + 0.25 * min(flexible_cluster, 4)
        if terminal_distance == 0:
            base_score += 0.65
        elif terminal_distance == 1:
            base_score += 0.3
        elif terminal_distance <= 3:
            base_score += 0.12
        if residue in {"G", "S", "N", "Q"}:
            base_score += 0.15
        if "DEL" in allowed_types:
            candidates.append(
                {
                    "type": "DEL",
                    "family": "loop_micro_indel_stabilizer",
                    "position": position,
                    "start": position,
                    "end": position,
                    "score": round(base_score + (0.2 if terminal_distance <= 1 else 0.0), 4),
                }
            )
        if "INS" in allowed_types:
            insert_seq = "P" if residue != "P" and (flexible_cluster >= 3 or terminal_distance <= 1) else "A"
            candidates.append(
                {
                    "type": "INS",
                    "family": "loop_micro_indel_stabilizer",
                    "position": position,
                    "seq": insert_seq,
                    "score": round(base_score - 0.02, 4),
                }
            )
        if "SUB" in allowed_types:
            replacement = _LOOP_SUB_MAP.get(residue)
            if replacement is None or replacement == residue:
                replacement = None
            if replacement is not None:
                candidates.append(
                    {
                        "type": "SUB",
                        "family": "loop_micro_indel_stabilizer",
                        "position": position,
                        "from": residue,
                        "to": replacement,
                        "score": round(base_score - 0.18, 4),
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
    candidates = (
        _glycine_candidates(sequence, constraints, history)
        + _proline_candidates(sequence, constraints, history)
        + _polar_swap_candidates(sequence, constraints, history)
        + _core_packing_candidates(sequence, constraints, history)
        + _loop_micro_indel_candidates(sequence, constraints, history)
    )

    selected = _select_diverse_candidates(candidates, max_mutations=max_mutations, min_gap=3, prefer_family_diversity=True)
    mutations = [_candidate_to_mutation(candidate) for candidate in selected]
    family_counts: dict[str, int] = {}
    for candidate in candidates:
        family = str(candidate.get("family") or "unknown")
        family_counts[family] = family_counts.get(family, 0) + 1

    notes = (
        "Selected deterministic stability bootstrap edits across glycine relief, proline relief, "
        "polar swaps, core packing rescue, and loop micro-indel families while respecting protected "
        "and previously failed positions."
    )
    return {
        "mutations": mutations,
        "notes": notes,
        "metadata": {
            "candidates_considered": len(candidates),
            "family_counts": family_counts,
        },
    }
