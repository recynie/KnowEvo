from __future__ import annotations

import inspect
import textwrap


_HYDROPHOBIC_RESIDUES = frozenset("AVILMFWYC")
_AROMATIC_RESIDUES = frozenset("FWYH")
_POLAR_RESIDUES = frozenset("NQST")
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


def _normalize_condition_signal(raw_score: float) -> float:
    if raw_score <= 0.0:
        return 0.0
    return float(raw_score / (1.0 + raw_score))


def _allowed_mutation_types(constraints: dict) -> set[str]:
    raw_items = constraints.get("allowed_mutation_types") or ["SUB"]
    return {str(item).strip().upper() for item in raw_items if str(item).strip()}


def _protected_positions(constraints: dict) -> set[int]:
    return {int(pos) for pos in constraints.get("protected_positions", [])}


def _window(sequence: str, position: int, radius: int = 3) -> str:
    center = position - 1
    start = max(0, center - radius)
    end = min(len(sequence), center + radius + 1)
    return sequence[start:end]


def _terminal_distance(sequence: str, position: int) -> int:
    return min(position - 1, len(sequence) - position)


def _candidate_to_mutation(candidate: dict) -> dict:
    mutation_type = str(candidate["type"])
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


def _select_diverse_candidates(
    candidates: list[dict],
    *,
    max_mutations: int,
    min_gap: int = 3,
    prefer_family_diversity: bool = False,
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


def _hydrophobic_patch_candidates(sequence: str, constraints: dict) -> list[dict]:
    if "SUB" not in _allowed_mutation_types(constraints):
        return []
    protected = _protected_positions(constraints)
    candidates: list[dict] = []
    for position, residue in enumerate(sequence, start=1):
        if residue not in _HYDROPHOBIC_RELIEF_MAP or position in protected:
            continue
        local = _window(sequence, position, radius=3)
        hydrophobic_count = sum(1 for aa in local if aa in _HYDROPHOBIC_RESIDUES)
        aromatic_count = sum(1 for aa in local if aa in _AROMATIC_RESIDUES)
        charge_count = sum(1 for aa in local if aa in _CHARGED_RESIDUES)
        score = 0.35
        score += 0.28 * min(hydrophobic_count, 6)
        score += 0.12 * min(aromatic_count, 3)
        if charge_count == 0:
            score += 0.25
        if _terminal_distance(sequence, position) <= 2:
            score += 0.12
        candidates.append(
            {
                "type": "SUB",
                "family": "hydrophobic_patch_relief",
                "position": position,
                "from": residue,
                "to": _HYDROPHOBIC_RELIEF_MAP[residue],
                "score": round(score, 4),
                "hydrophobic_count": hydrophobic_count,
                "aromatic_count": aromatic_count,
                "charge_count": charge_count,
            }
        )
    return sorted(candidates, key=lambda item: (item["score"], -item["position"]), reverse=True)


def _charge_redistribution_candidates(sequence: str, constraints: dict) -> list[dict]:
    if "SUB" not in _allowed_mutation_types(constraints):
        return []
    protected = _protected_positions(constraints)
    candidates: list[dict] = []
    for position, residue in enumerate(sequence, start=1):
        if residue not in _CHARGE_REDISTRIBUTION_MAP or position in protected:
            continue
        local = _window(sequence, position, radius=3)
        hydrophobic_count = sum(1 for aa in local if aa in _HYDROPHOBIC_RESIDUES)
        charged_count = sum(1 for aa in local if aa in _CHARGED_RESIDUES)
        net_charge = sum(1 for aa in local if aa in {"K", "R"}) - sum(1 for aa in local if aa in {"D", "E"})
        if hydrophobic_count < 2 and charged_count >= 2:
            continue
        replacement = _CHARGE_REDISTRIBUTION_MAP[residue]
        score = 0.25
        score += 0.2 * min(hydrophobic_count, 5)
        if charged_count == 0:
            score += 0.35
        elif abs(net_charge) >= 2:
            score += 0.15
        if residue in _HYDROPHOBIC_RESIDUES:
            score += 0.2
        candidates.append(
            {
                "type": "SUB",
                "family": "charge_redistribution",
                "position": position,
                "from": residue,
                "to": replacement,
                "score": round(score, 4),
                "hydrophobic_count": hydrophobic_count,
                "charged_count": charged_count,
                "net_charge": net_charge,
            }
        )
    return sorted(candidates, key=lambda item: (item["score"], -item["position"]), reverse=True)


def _aromatic_patch_candidates(sequence: str, constraints: dict) -> list[dict]:
    if "SUB" not in _allowed_mutation_types(constraints):
        return []
    protected = _protected_positions(constraints)
    candidates: list[dict] = []
    for position, residue in enumerate(sequence, start=1):
        if residue not in _AROMATIC_RELIEF_MAP or position in protected:
            continue
        local = _window(sequence, position, radius=2)
        aromatic_count = sum(1 for aa in local if aa in _AROMATIC_RESIDUES)
        hydrophobic_count = sum(1 for aa in local if aa in _HYDROPHOBIC_RESIDUES)
        if aromatic_count < 2:
            continue
        score = 0.35
        score += 0.35 * min(aromatic_count, 4)
        score += 0.15 * min(hydrophobic_count, 4)
        candidates.append(
            {
                "type": "SUB",
                "family": "aromatic_patch_breakup",
                "position": position,
                "from": residue,
                "to": _AROMATIC_RELIEF_MAP[residue],
                "score": round(score, 4),
                "aromatic_count": aromatic_count,
                "hydrophobic_count": hydrophobic_count,
            }
        )
    return sorted(candidates, key=lambda item: (item["score"], -item["position"]), reverse=True)


def _tail_edit_candidates(sequence: str, constraints: dict) -> list[dict]:
    allowed_types = _allowed_mutation_types(constraints)
    protected = _protected_positions(constraints)
    candidates: list[dict] = []
    sequence_length = len(sequence)
    if sequence_length < 4:
        return []

    def _tail_segment(start: int, end: int) -> str:
        return sequence[start - 1 : end]

    terminal_windows = [
        ("n_term", 1, min(sequence_length, 4)),
        ("c_term", max(1, sequence_length - 3), sequence_length),
    ]
    for tail_name, start, end in terminal_windows:
        segment = _tail_segment(start, end)
        low_complexity_count = sum(1 for aa in segment if aa in _LOW_COMPLEXITY_RESIDUES)
        hydrophobic_count = sum(1 for aa in segment if aa in _HYDROPHOBIC_RESIDUES)
        if low_complexity_count < 2 and hydrophobic_count < 3:
            continue
        score = 0.45 + 0.12 * low_complexity_count + 0.18 * hydrophobic_count
        if "DEL" in allowed_types:
            delete_position = end if tail_name == "c_term" else start
            if delete_position not in protected:
                candidates.append(
                    {
                        "type": "DEL",
                        "family": "tail_low_complexity_editor",
                        "position": delete_position,
                        "start": delete_position,
                        "end": delete_position,
                        "score": round(score + 0.25, 4),
                        "tail_name": tail_name,
                    }
                )
        if "INS" in allowed_types:
            insert_position = end if tail_name == "c_term" else start
            if insert_position not in protected:
                candidates.append(
                    {
                        "type": "INS",
                        "family": "tail_low_complexity_editor",
                        "position": insert_position,
                        "seq": "D" if hydrophobic_count >= low_complexity_count else "S",
                        "score": round(score, 4),
                        "tail_name": tail_name,
                    }
                )
        if "SUB" in allowed_types:
            replace_position = end if tail_name == "c_term" else start
            if replace_position not in protected:
                residue = sequence[replace_position - 1]
                replacement = _HYDROPHOBIC_RELIEF_MAP.get(residue) or _CHARGE_REDISTRIBUTION_MAP.get(residue) or "S"
                candidates.append(
                    {
                        "type": "SUB",
                        "family": "tail_low_complexity_editor",
                        "position": replace_position,
                        "from": residue,
                        "to": replacement,
                        "score": round(score - 0.1, 4),
                        "tail_name": tail_name,
                    }
                )
    return sorted(candidates, key=lambda item: (item["score"], -int(item["position"])), reverse=True)


class _SequenceOnlySolubilitySupport:
    def _record(self, stage: str, message: str, data: dict | None = None) -> None:
        if hasattr(self, "record_trajectory"):
            self.record_trajectory(stage, message=message, data=data or {})

    def _record_artifact_evidence(self, info: dict) -> None:
        task_artifacts = info.get("task_artifacts") or {}
        self._record(
            "artifact_load",
            "loaded task artifacts for sequence-only solubility bootstrap",
            {
                "task_artifact_keys": sorted(str(key) for key in task_artifacts.keys()),
                "task_artifact_count": len(task_artifacts),
                "sequence_only": True,
            },
        )

    def _record_condition(
        self,
        *,
        family: str,
        sequence: str,
        candidates: list[dict],
        raw_score: float,
    ) -> float:
        density = 0.0 if not sequence else len(candidates) / len(sequence)
        condition_score = _normalize_condition_signal(raw_score + 1.1 * density)
        self._record(
            "condition_features",
            "computed sequence-only solubility bootstrap features",
            {
                "family": family,
                "sequence_length": len(sequence),
                "candidate_count": len(candidates),
                "candidate_density": round(density, 4),
                "top_candidates": candidates[:5],
            },
        )
        self._record(
            "condition_scoring",
            "assembled sequence-only solubility bootstrap condition score",
            {
                "family": family,
                "raw_condition_score": round(raw_score + 1.1 * density, 4),
                "condition_score": round(condition_score, 4),
                "selection_rule": "activate when task-fit solubility candidates remain",
            },
        )
        return condition_score

    def _record_action(
        self,
        *,
        family: str,
        selected: list[dict],
        max_mutations: int,
        selection_mode: str,
    ) -> None:
        self._record(
            "candidate_filtering",
            "enumerated sequence-only solubility candidates",
            {
                "family": family,
                "candidate_count": len(selected),
                "max_mutations": max_mutations,
                "selection_mode": selection_mode,
            },
        )
        self._record(
            "mutation_emit",
            "emitted sequence-only solubility bootstrap mutations",
            {
                "family": family,
                "mutation_count": len(selected),
                "mutations": [_candidate_to_mutation(item) for item in selected],
                "selection_mode": selection_mode,
            },
        )


class StrategyHydrophobicPatchRelief(_SequenceOnlySolubilitySupport):
    def __init__(self) -> None:
        self.mechanism = "Sequence-only hydrophobic patch relief that targets local surface-like hydrophobic clustering"

    def condition(self, info: dict) -> float:
        sequence = str(info.get("sequence", "") or "").strip().upper()
        candidates = _hydrophobic_patch_candidates(sequence, info.get("constraints") or {})
        self._record_artifact_evidence(info)
        raw_score = (candidates[0]["score"] + 0.18 * min(len(candidates), 4)) if candidates else 0.0
        return self._record_condition(
            family="hydrophobic_patch_relief",
            sequence=sequence,
            candidates=candidates,
            raw_score=raw_score,
        )

    def action(self, info: dict, current_seq: str) -> list[dict]:
        constraints = info.get("constraints") or {}
        max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))
        candidates = _hydrophobic_patch_candidates(str(current_seq or "").strip().upper(), constraints)
        selected = _select_diverse_candidates(candidates, max_mutations=max_mutations, min_gap=2)
        self._record_action(
            family="hydrophobic_patch_relief",
            selected=selected,
            max_mutations=max_mutations,
            selection_mode="hydrophobic_patch_relief",
        )
        return [_candidate_to_mutation(item) for item in selected]


class StrategyChargeRedistribution(_SequenceOnlySolubilitySupport):
    def __init__(self) -> None:
        self.mechanism = "Sequence-only charge redistribution that solubilizes weakly charged surface-like patches"

    def condition(self, info: dict) -> float:
        sequence = str(info.get("sequence", "") or "").strip().upper()
        candidates = _charge_redistribution_candidates(sequence, info.get("constraints") or {})
        self._record_artifact_evidence(info)
        raw_score = (candidates[0]["score"] + 0.16 * min(len(candidates), 4)) if candidates else 0.0
        return self._record_condition(
            family="charge_redistribution",
            sequence=sequence,
            candidates=candidates,
            raw_score=raw_score,
        )

    def action(self, info: dict, current_seq: str) -> list[dict]:
        constraints = info.get("constraints") or {}
        max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))
        candidates = _charge_redistribution_candidates(str(current_seq or "").strip().upper(), constraints)
        selected = _select_diverse_candidates(candidates, max_mutations=max_mutations, min_gap=3)
        self._record_action(
            family="charge_redistribution",
            selected=selected,
            max_mutations=max_mutations,
            selection_mode="charge_redistribution",
        )
        return [_candidate_to_mutation(item) for item in selected]


class StrategyAromaticPatchBreakup(_SequenceOnlySolubilitySupport):
    def __init__(self) -> None:
        self.mechanism = "Sequence-only aromatic patch breakup that weakens local pi-stacking driven self-association"

    def condition(self, info: dict) -> float:
        sequence = str(info.get("sequence", "") or "").strip().upper()
        candidates = _aromatic_patch_candidates(sequence, info.get("constraints") or {})
        self._record_artifact_evidence(info)
        raw_score = (candidates[0]["score"] + 0.14 * min(len(candidates), 3)) if candidates else 0.0
        return self._record_condition(
            family="aromatic_patch_breakup",
            sequence=sequence,
            candidates=candidates,
            raw_score=raw_score,
        )

    def action(self, info: dict, current_seq: str) -> list[dict]:
        constraints = info.get("constraints") or {}
        max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))
        candidates = _aromatic_patch_candidates(str(current_seq or "").strip().upper(), constraints)
        selected = _select_diverse_candidates(candidates, max_mutations=min(max_mutations, 2), min_gap=2)
        self._record_action(
            family="aromatic_patch_breakup",
            selected=selected,
            max_mutations=max_mutations,
            selection_mode="aromatic_patch_breakup",
        )
        return [_candidate_to_mutation(item) for item in selected]


class StrategySurfaceMultiSiteSolubilizer(_SequenceOnlySolubilitySupport):
    def __init__(self) -> None:
        self.mechanism = "Sequence-only multi-site surface solubilizer that composes orthogonal low-risk edits across surface-like patches"

    def _union_candidates(self, sequence: str, constraints: dict) -> list[dict]:
        combined = [
            *(_hydrophobic_patch_candidates(sequence, constraints)[:6]),
            *(_charge_redistribution_candidates(sequence, constraints)[:6]),
            *(_aromatic_patch_candidates(sequence, constraints)[:4]),
        ]
        deduped: dict[tuple[int, str], dict] = {}
        for candidate in combined:
            key = (int(candidate.get("position", 0)), str(candidate.get("family") or ""))
            existing = deduped.get(key)
            if existing is None or float(candidate["score"]) > float(existing["score"]):
                deduped[key] = dict(candidate)
        return sorted(deduped.values(), key=lambda item: (item["score"], -item["position"]), reverse=True)

    def condition(self, info: dict) -> float:
        sequence = str(info.get("sequence", "") or "").strip().upper()
        constraints = info.get("constraints") or {}
        candidates = self._union_candidates(sequence, constraints)
        self._record_artifact_evidence(info)
        family_count = len({str(item.get("family") or "") for item in candidates[:8]})
        raw_score = 0.0
        if candidates:
            raw_score = candidates[0]["score"] + 0.25 * min(family_count, 3) + 0.15 * min(len(candidates), 6)
        return self._record_condition(
            family="surface_multi_site_solubilizer",
            sequence=sequence,
            candidates=candidates,
            raw_score=raw_score,
        )

    def action(self, info: dict, current_seq: str) -> list[dict]:
        constraints = info.get("constraints") or {}
        max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))
        candidates = self._union_candidates(str(current_seq or "").strip().upper(), constraints)
        selected = _select_diverse_candidates(
            candidates,
            max_mutations=max_mutations,
            min_gap=3,
            prefer_family_diversity=True,
        )
        self._record_action(
            family="surface_multi_site_solubilizer",
            selected=selected,
            max_mutations=max_mutations,
            selection_mode="surface_multi_site_solubilizer",
        )
        return [_candidate_to_mutation(item) for item in selected]


class StrategyTailLowComplexityEditor(_SequenceOnlySolubilitySupport):
    def __init__(self) -> None:
        self.mechanism = "Sequence-only terminal low-complexity editor that can emit micro deletions, insertions, or fallback substitutions"

    def condition(self, info: dict) -> float:
        sequence = str(info.get("sequence", "") or "").strip().upper()
        candidates = _tail_edit_candidates(sequence, info.get("constraints") or {})
        self._record_artifact_evidence(info)
        raw_score = (candidates[0]["score"] + 0.1 * min(len(candidates), 3)) if candidates else 0.0
        return self._record_condition(
            family="tail_low_complexity_editor",
            sequence=sequence,
            candidates=candidates,
            raw_score=raw_score,
        )

    def action(self, info: dict, current_seq: str) -> list[dict]:
        constraints = info.get("constraints") or {}
        max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))
        candidates = _tail_edit_candidates(str(current_seq or "").strip().upper(), constraints)
        selected = candidates[:1]
        self._record_action(
            family="tail_low_complexity_editor",
            selected=selected,
            max_mutations=max_mutations,
            selection_mode="tail_low_complexity_editor",
        )
        return [_candidate_to_mutation(item) for item in selected]


DEFAULT_BLOCK_CLASSES = [
    StrategyHydrophobicPatchRelief,
    StrategyChargeRedistribution,
    StrategyAromaticPatchBreakup,
    StrategySurfaceMultiSiteSolubilizer,
    StrategyTailLowComplexityEditor,
]


def _render_default_block_source(block_cls: type) -> str:
    parts = [
        "from __future__ import annotations",
        f"_HYDROPHOBIC_RESIDUES = frozenset({repr(''.join(sorted(_HYDROPHOBIC_RESIDUES)))})",
        f"_AROMATIC_RESIDUES = frozenset({repr(''.join(sorted(_AROMATIC_RESIDUES)))})",
        f"_POLAR_RESIDUES = frozenset({repr(''.join(sorted(_POLAR_RESIDUES)))})",
        f"_CHARGED_RESIDUES = frozenset({repr(''.join(sorted(_CHARGED_RESIDUES)))})",
        f"_LOW_COMPLEXITY_RESIDUES = frozenset({repr(''.join(sorted(_LOW_COMPLEXITY_RESIDUES)))})",
        f"_HYDROPHOBIC_RELIEF_MAP = {repr(_HYDROPHOBIC_RELIEF_MAP)}",
        f"_CHARGE_REDISTRIBUTION_MAP = {repr(_CHARGE_REDISTRIBUTION_MAP)}",
        f"_AROMATIC_RELIEF_MAP = {repr(_AROMATIC_RELIEF_MAP)}",
        inspect.getsource(_normalize_condition_signal),
        inspect.getsource(_allowed_mutation_types),
        inspect.getsource(_protected_positions),
        inspect.getsource(_window),
        inspect.getsource(_terminal_distance),
        inspect.getsource(_candidate_to_mutation),
        inspect.getsource(_select_diverse_candidates),
        inspect.getsource(_hydrophobic_patch_candidates),
        inspect.getsource(_charge_redistribution_candidates),
        inspect.getsource(_aromatic_patch_candidates),
        inspect.getsource(_tail_edit_candidates),
        inspect.getsource(_SequenceOnlySolubilitySupport),
        inspect.getsource(block_cls),
    ]
    return "\n\n\n".join(textwrap.dedent(part).strip() for part in parts if part).strip()


DEFAULT_BLOCK_SOURCES = [_render_default_block_source(block_cls) for block_cls in DEFAULT_BLOCK_CLASSES]
