from __future__ import annotations



import inspect

import textwrap





def _normalize_condition_signal(raw_score: float) -> float:

    if raw_score <= 0.0:

        return 0.0

    return float(raw_score / (1.0 + raw_score))





def _distance_sq(coord_a: tuple[float, float, float], coord_b: tuple[float, float, float]) -> float:

    dx = coord_a[0] - coord_b[0]

    dy = coord_a[1] - coord_b[1]

    dz = coord_a[2] - coord_b[2]

    return (dx * dx) + (dy * dy) + (dz * dz)





class _StructureAwareSupport:

    _BACKBONE_ATOMS = ("N", "CA", "C", "O")



    def _record(self, stage: str, message: str, data: dict | None = None) -> None:

        if hasattr(self, "record_trajectory"):

            payload = dict(data) if isinstance(data, dict) else {}

            if not payload:

                payload = {"reason": message, "event_stage": stage}

            self.record_trajectory(stage, message=message, data=payload)



    def _protected_positions(self, constraints: dict) -> set[int]:

        return {int(pos) for pos in constraints.get("protected_positions", [])}



    def _window(self, sequence: str, position: int, radius: int = 2) -> str:

        center = position - 1

        start = max(0, center - radius)

        end = min(len(sequence), center + radius + 1)

        return sequence[start:end]



    def _structure_note_fields(self, info: dict) -> dict:

        structure_info = info.get("wild_type_structure") or {}

        payload: dict = {}

        note_path = str(structure_info.get("note_path") or "").strip()

        if note_path:

            payload["note_path"] = note_path

        reason = str(structure_info.get("reason") or "").strip()

        if reason:

            payload["reason"] = reason

        source = str(structure_info.get("source") or "").strip()

        if source:

            payload["source"] = source

        return payload



    def _record_sequence_fallback(self, info: dict, *, stage: str, fallback_name: str) -> None:

        self._record(

            "structure_load",

            "wild-type structure is unavailable; using sequence-only fallback",

            {"stage": stage, "fallback_name": fallback_name, **self._structure_note_fields(info)},

        )



    def _record_sequence_fallback_condition_scoring(

        self,

        *,

        score_components: dict,

        raw_score: float,

        condition_score: float,

        top_candidate: dict | None,

    ) -> None:

        payload = {

            "score_components": score_components,

            "raw_condition_score": round(raw_score, 3),

            "condition_score": round(condition_score, 3),

        }

        if top_candidate:

            payload["top_candidate"] = top_candidate

        self._record(

            "condition_scoring",

            "assembled the final condition score from sequence-only fallback signals",

            payload,

        )



    def _record_sequence_fallback_mutation_emit(self, mutations: list[dict], *, decision_rule: str) -> None:

        self._record(

            "mutation_emit",

            "emitted final mutation list from ranked sequence-only fallback candidates",

            {

                "decision_rule": decision_rule,

                "mutation_count": len(mutations),

                "mutations": mutations[:4],

            },

        )



    def _load_structure_features(self, info: dict) -> dict | None:

        structure_info = info.get("wild_type_structure") or {}

        pdb_path = str(structure_info.get("pdb_path") or "").strip()

        sequence = str(info.get("sequence", "") or "").strip().upper()

        if not pdb_path or not sequence:

            return None



        cache_key = (pdb_path, sequence)

        if getattr(self, "_structure_cache_key", None) == cache_key:

            return getattr(self, "_structure_cache", None)



        try:

            from Bio.PDB import PDBParser



            parser = PDBParser(QUIET=True)

            structure = parser.get_structure("wt", pdb_path)

        except Exception as exc:

            features = {"error": f"{type(exc).__name__}: {exc}"}

            self._structure_cache_key = cache_key

            self._structure_cache = features

            return features



        residues: list[dict] = []

        for residue in structure.get_residues():

            if residue.id[0] != " ":

                continue

            if "CA" not in residue:

                continue

            coord = tuple(float(value) for value in residue["CA"].coord)

            backbone_bfactors = [

                float(residue[atom_name].get_bfactor())

                for atom_name in self._BACKBONE_ATOMS

                if atom_name in residue

            ]

            residues.append(

                {

                    "coord": coord,

                    "backbone_bfactor": (

                        round(sum(backbone_bfactors) / len(backbone_bfactors), 3)

                        if backbone_bfactors

                        else None

                    ),

                }

            )



        if not residues:

            features = {"error": "no_parseable_residues"}

            self._structure_cache_key = cache_key

            self._structure_cache = features

            return features



        usable_length = min(len(sequence), len(residues))

        positions: dict[int, dict] = {}

        total_contacts = 0

        bfactor_values: list[float] = []

        for index in range(usable_length):

            coord = residues[index]["coord"]

            close_positions: list[int] = []

            near_positions: list[int] = []

            for other_index in range(usable_length):

                if other_index == index:

                    continue

                other_coord = residues[other_index]["coord"]

                dist_sq = _distance_sq(coord, other_coord)

                if dist_sq <= 64.0:

                    close_positions.append(other_index + 1)

                if dist_sq <= 100.0:

                    near_positions.append(other_index + 1)

            contact_count = len(close_positions)

            total_contacts += contact_count

            backbone_bfactor = residues[index]["backbone_bfactor"]

            if isinstance(backbone_bfactor, (int, float)):

                bfactor_values.append(float(backbone_bfactor))

            positions[index + 1] = {

                "position": index + 1,

                "aa": sequence[index],

                "contact_count": contact_count,

                "nearby_positions": near_positions,

                "backbone_bfactor": backbone_bfactor,

            }



        features = {

            "error": None,

            "positions": positions,

            "summary": {

                "sequence_length": len(sequence),

                "structure_length": len(residues),

                "usable_length": usable_length,

                "coverage": round(usable_length / max(1, len(sequence)), 3),

                "mean_contact_count": round(total_contacts / max(1, usable_length), 3),

                "mean_backbone_bfactor": (

                    round(sum(bfactor_values) / len(bfactor_values), 3)

                    if bfactor_values

                    else None

                ),

            },

        }

        self._structure_cache_key = cache_key

        self._structure_cache = features

        return features



    def _get_structure_features(self, info: dict, *, stage: str) -> dict | None:

        features = self._load_structure_features(info)

        if not features:

            self._record(

                "structure_load",

                "wild-type structure is unavailable",

                {"stage": stage, **self._structure_note_fields(info)},

            )

            return None

        if features.get("error"):

            self._record(

                "structure_load",

                "wild-type structure could not be parsed",

                {"stage": stage, "error": features["error"], **self._structure_note_fields(info)},

            )

            return None

        self._record(

            "structure_load",

            "loaded wild-type structure features",

            {"stage": stage, **features["summary"]},

        )

        self._record(

            "structure_features",

            "derived reusable residue-level structure signals",

            {

                "stage": stage,

                **features["summary"],

                "sample_positions": self._structure_preview(features),

            },

        )

        return features



    def _emit_noop(self, stage: str, reason: str, **payload: object) -> None:

        payload_dict = dict(payload)

        if "reason" not in payload_dict:

            payload_dict["reason"] = reason

        if "event_stage" not in payload_dict:

            payload_dict["event_stage"] = stage

        if hasattr(self, "_record"):

            self._record(stage, reason, payload_dict)

        elif hasattr(self, "record_trajectory"):

            self.record_trajectory(stage, message=reason, data=payload_dict)



    def _structure_preview(self, structure_features: dict, *, limit: int = 4) -> list[dict]:

        positions = structure_features.get("positions") or {}

        preview: list[dict] = []

        for position in sorted(positions)[:limit]:

            residue = positions.get(position) or {}

            preview.append(

                {

                    "position": position,

                    "aa": residue.get("aa"),

                    "contact_count": residue.get("contact_count"),

                    "backbone_bfactor": residue.get("backbone_bfactor"),

                }

            )

        return preview



    def _record_condition_scoring(

        self,

        *,

        score_components: dict,

        raw_score: float,

        condition_score: float,

        top_candidate: dict | None,

    ) -> None:

        payload = {

            "score_components": score_components,

            "raw_condition_score": round(raw_score, 3),

            "condition_score": round(condition_score, 3),

        }

        if top_candidate:

            payload["top_candidate"] = top_candidate

        self._record(

            "condition_scoring",

            "assembled the final condition score from logged structural signals",

            payload,

        )



    def _record_mutation_emit(self, mutations: list[dict], *, decision_rule: str) -> None:

        self._record(

            "mutation_emit",

            "emitted final mutation list from ranked structure-aware candidates",

            {

                "decision_rule": decision_rule,

                "mutation_count": len(mutations),

                "mutations": mutations[:4],

            },

        )





class StrategyGlycineEntropyRelief(_StructureAwareSupport):

    _HYDROPHOBIC = set("AVLIMFWYC")

    _POLAR = set("DENQSTKHR")



    def __init__(self):

        self.mechanism = (

            "Target glycine positions that look surface-exposed in the wild-type structure "

            "and retain good backbone confidence, then relieve local flexibility with G->A. "

            "If no structure is available, fall back to sequence-only glycine hotspot heuristics."

        )



    def _rank_candidates(self, sequence: str, constraints: dict, structure_features: dict) -> tuple[list[dict], int]:

        protected = self._protected_positions(constraints)

        total_glycines = sequence.count("G")

        positions = structure_features["positions"]

        candidates: list[dict] = []



        for position, aa in enumerate(sequence, start=1):

            if aa != "G" or position in protected:

                continue

            residue = positions.get(position)

            if residue is None:

                continue



            window = self._window(sequence, position, radius=2)

            hydrophobic_count = sum(1 for item in window if item in self._HYDROPHOBIC)

            polar_count = sum(1 for item in window if item in self._POLAR)

            gp_cluster = max(0, sum(1 for item in window if item in {"G", "P"}) - 1)

            contact_count = residue["contact_count"]

            backbone_bfactor = float(residue.get("backbone_bfactor") or 0.0)



            score = 0.0

            if contact_count <= 7:

                score += 1.0

            elif contact_count <= 10:

                score += 0.45

            else:

                score -= 0.55

            if backbone_bfactor >= 70.0:

                score += 0.55

            elif backbone_bfactor >= 55.0:

                score += 0.2

            else:

                score -= 0.35

            score += 0.12 * min(polar_count, 3)

            if hydrophobic_count <= 2:

                score += 0.2

            if gp_cluster <= 1:

                score += 0.25

            else:

                score -= 0.18 * gp_cluster



            if score <= 0.9:

                continue



            candidates.append(

                {

                    "position": position,

                    "score": round(score, 3),

                    "contact_count": contact_count,

                    "backbone_bfactor": round(backbone_bfactor, 3),

                    "polar_count": polar_count,

                    "hydrophobic_count": hydrophobic_count,

                    "gp_cluster": gp_cluster,

                }

            )



        candidates.sort(key=lambda item: (item["score"], -item["position"]), reverse=True)

        return candidates, total_glycines



    def _rank_sequence_fallback_candidates(self, sequence: str, constraints: dict) -> tuple[list[dict], int]:

        protected = self._protected_positions(constraints)

        total_glycines = sequence.count("G")

        candidates: list[dict] = []



        for position, aa in enumerate(sequence, start=1):

            if aa != "G" or position in protected:

                continue



            window = self._window(sequence, position, radius=2)

            hydrophobic_count = sum(1 for item in window if item in self._HYDROPHOBIC)

            polar_count = sum(1 for item in window if item in self._POLAR)

            gp_cluster = max(0, sum(1 for item in window if item in {"G", "P"}) - 1)

            terminal_distance = min(position - 1, len(sequence) - position)



            score = 0.35

            score += 0.35 * min(gp_cluster, 2)

            if polar_count >= 2:

                score += 0.35

            elif polar_count == 1:

                score += 0.15

            if hydrophobic_count <= 1:

                score += 0.25

            elif hydrophobic_count >= 4:

                score -= 0.2

            if terminal_distance <= 2:

                score += 0.15



            if score <= 0.95:

                continue



            candidates.append(

                {

                    "position": position,

                    "score": round(score, 3),

                    "polar_count": polar_count,

                    "hydrophobic_count": hydrophobic_count,

                    "gp_cluster": gp_cluster,

                    "terminal_distance": terminal_distance,

                }

            )



        candidates.sort(key=lambda item: (item["score"], -item["position"]), reverse=True)

        return candidates, total_glycines



    def condition(self, info: dict) -> float:

        sequence = str(info.get("sequence", "") or "").strip().upper()

        constraints = info.get("constraints") or {}

        structure_features = self._get_structure_features(info, stage="condition")

        if not structure_features:

            self._record_sequence_fallback(

                info,

                stage="condition",

                fallback_name="glycine_entropy_relief",

            )

            candidates, total_glycines = self._rank_sequence_fallback_candidates(sequence, constraints)

            candidate_coverage = len(candidates) / max(total_glycines, 1)

            raw_score = 0.0

            if total_glycines >= 1 and candidates:

                raw_score = (

                    candidates[0]["score"]

                    + 0.25 * min(len(candidates), 4)

                    + 1.6 * candidate_coverage

                )



            condition_score = _normalize_condition_signal(raw_score)

            self._record(

                "condition_features",

                "ranked glycine entropy-relief opportunities with sequence-only fallback heuristics",

                {

                    "total_glycines": total_glycines,

                    "candidate_count": len(candidates),

                    "candidate_coverage": round(candidate_coverage, 3),

                    "top_candidates": candidates[:5],

                    "raw_condition_score": round(raw_score, 3),

                    "condition_score": round(condition_score, 3),

                },

            )

            self._record_sequence_fallback_condition_scoring(

                score_components={

                    "top_candidate_score": round(candidates[0]["score"], 3) if candidates else 0.0,

                    "candidate_count_bonus": round(0.25 * min(len(candidates), 4), 3),

                    "coverage_bonus": round(1.6 * candidate_coverage, 3),

                    "total_glycines": total_glycines,

                },

                raw_score=raw_score,

                condition_score=condition_score,

                top_candidate=candidates[0] if candidates else None,

            )

            return condition_score



        candidates, total_glycines = self._rank_candidates(sequence, constraints, structure_features)

        candidate_coverage = len(candidates) / max(total_glycines, 1)

        raw_score = 0.0

        if total_glycines >= 1 and candidates:

            raw_score = (

                candidates[0]["score"]

                + 0.35 * min(len(candidates), 4)

                + 2.4 * candidate_coverage

            )



        condition_score = _normalize_condition_signal(raw_score)

        self._record(

            "condition_features",

            "ranked glycine entropy-relief opportunities with structure support",

            {

                "total_glycines": total_glycines,

                "candidate_count": len(candidates),

                "candidate_coverage": round(candidate_coverage, 3),

                "top_candidates": candidates[:5],

                "raw_condition_score": round(raw_score, 3),

                "condition_score": round(condition_score, 3),

            },

        )

        self._record_condition_scoring(

            score_components={

                "top_candidate_score": round(candidates[0]["score"], 3) if candidates else 0.0,

                "candidate_count_bonus": round(0.35 * min(len(candidates), 4), 3),

                "coverage_bonus": round(2.4 * candidate_coverage, 3),

                "total_glycines": total_glycines,

            },

            raw_score=raw_score,

            condition_score=condition_score,

            top_candidate=candidates[0] if candidates else None,

        )

        return condition_score



    def action(self, info: dict, current_seq: str) -> list[dict]:

        sequence = str(current_seq or "").strip().upper()

        constraints = info.get("constraints") or {}

        allowed_types = {str(item) for item in constraints.get("allowed_mutation_types", [])}

        if allowed_types and "SUB" not in allowed_types:

            self._emit_noop(

                "action_guardrail",

                "substitutions are not allowed for this sample",

                allowed_mutation_types=sorted(allowed_types),

            )

            return []



        structure_features = self._get_structure_features(info, stage="action")

        if not structure_features:

            self._record_sequence_fallback(

                info,

                stage="action",

                fallback_name="glycine_entropy_relief",

            )

            candidates, _ = self._rank_sequence_fallback_candidates(sequence, constraints)

            if not candidates:

                self._emit_noop("candidate_filtering", "no glycine candidates survived sequence-only fallback filtering")

                return []



            max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))

            selected = candidates[:max_mutations]

            self._record(

                "candidate_filtering",

                "retained glycine candidates after sequence-only fallback filtering",

                {

                    "candidate_count": len(candidates),

                    "selection_rule": "prefer glycine-rich and polar local windows when no structure is available",

                    "selected_preview": selected[:5],

                },

            )

            mutations = [

                {

                    "type": "SUB",

                    "parameters": {"pos": candidate["position"], "from": "G", "to": "A"},

                    "reason": (

                        "sequence-only glycine entropy relief fallback, "

                        f"polar_count={candidate['polar_count']}, "

                        f"hydrophobic_count={candidate['hydrophobic_count']}, "

                        f"gp_cluster={candidate['gp_cluster']}, "

                        f"score={candidate['score']:.2f}"

                    ),

                }

                for candidate in selected

            ]

            self._record(

                "action_ranking",

                "selected glycine entropy-relief substitutions with sequence-only fallback",

                {

                    "max_mutations": max_mutations,

                    "selected_candidates": selected,

                    "selection_rule": "take the highest sequence-only glycine hotspot scores",

                },

            )

            self._record_sequence_fallback_mutation_emit(

                mutations,

                decision_rule="emit top-ranked sequence-only glycine substitutions up to max_mutations",

            )

            return mutations



        candidates, _ = self._rank_candidates(sequence, constraints, structure_features)

        if not candidates:

            self._emit_noop("candidate_filtering", "no glycine candidates survived structure-aware filtering")

            return []



        max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))

        selected = candidates[:max_mutations]

        self._record(

            "candidate_filtering",

            "retained surface-like glycine candidates after structure-aware filtering",

            {

                "candidate_count": len(candidates),

                "selection_rule": "prefer low-contact, high-bfactor glycines with small GP clusters",

                "selected_preview": selected[:5],

            },

        )

        mutations = [

            {

                "type": "SUB",

                "parameters": {"pos": candidate["position"], "from": "G", "to": "A"},

                "reason": (

                    "structure-aware glycine entropy relief, "

                    f"contact_count={candidate['contact_count']}, "

                    f"backbone_bfactor={candidate['backbone_bfactor']:.1f}, "

                    f"gp_cluster={candidate['gp_cluster']}, "

                    f"score={candidate['score']:.2f}"

                ),

            }

            for candidate in selected

        ]

        self._record(

            "action_ranking",

            "selected glycine entropy-relief substitutions",

            {

                "max_mutations": max_mutations,

                "selected_candidates": selected,

                "selection_rule": "take the highest composite structure-aware glycine scores",

            },

        )

        self._record_mutation_emit(

            mutations,

            decision_rule="emit top-ranked glycine entropy-relief substitutions up to max_mutations",

        )

        return mutations





class StrategyProlineRigidityRelief(_StructureAwareSupport):

    _HYDROPHOBIC = set("AVLIMFWYC")



    def __init__(self):

        self.mechanism = (

            "Target isolated, low-contact prolines that look like flexible surface kinks "

            "in the wild-type structure and replace them conservatively. "

            "If no structure is available, fall back to sequence-only proline relief heuristics."

        )



    def _rank_candidates(self, sequence: str, constraints: dict, structure_features: dict) -> tuple[list[dict], int]:

        protected = self._protected_positions(constraints)

        total_prolines = sequence.count("P")

        positions = structure_features["positions"]

        candidates: list[dict] = []



        for position, aa in enumerate(sequence, start=1):

            if aa != "P" or position in protected:

                continue

            residue = positions.get(position)

            if residue is None:

                continue



            window = self._window(sequence, position, radius=2)

            hydrophobic_count = sum(1 for item in window if item in self._HYDROPHOBIC)

            pro_cluster = max(0, window.count("P") - 1)

            gly_pro_cluster = max(0, sum(1 for item in window if item in {"G", "P"}) - 1)

            contact_count = residue["contact_count"]

            backbone_bfactor = float(residue.get("backbone_bfactor") or 0.0)

            replacement = "A" if hydrophobic_count <= 2 else "L"



            score = 0.0

            if contact_count <= 7:

                score += 0.95

            elif contact_count <= 10:

                score += 0.4

            else:

                score -= 0.55

            if backbone_bfactor >= 68.0:

                score += 0.45

            elif backbone_bfactor >= 55.0:

                score += 0.15

            else:

                score -= 0.25

            if pro_cluster == 0:

                score += 0.3

            else:

                score -= 0.2 * pro_cluster

            if gly_pro_cluster <= 1:

                score += 0.2

            else:

                score -= 0.15 * gly_pro_cluster



            if score <= 0.9:

                continue



            candidates.append(

                {

                    "position": position,

                    "score": round(score, 3),

                    "replacement": replacement,

                    "contact_count": contact_count,

                    "backbone_bfactor": round(backbone_bfactor, 3),

                    "pro_cluster": pro_cluster,

                    "gly_pro_cluster": gly_pro_cluster,

                    "hydrophobic_count": hydrophobic_count,

                }

            )



        candidates.sort(key=lambda item: (item["score"], -item["position"]), reverse=True)

        return candidates, total_prolines



    def _rank_sequence_fallback_candidates(self, sequence: str, constraints: dict) -> tuple[list[dict], int]:

        protected = self._protected_positions(constraints)

        total_prolines = sequence.count("P")

        candidates: list[dict] = []



        for position, aa in enumerate(sequence, start=1):

            if aa != "P" or position in protected:

                continue



            window = self._window(sequence, position, radius=2)

            hydrophobic_count = sum(1 for item in window if item in self._HYDROPHOBIC)

            pro_cluster = max(0, window.count("P") - 1)

            gly_pro_cluster = max(0, sum(1 for item in window if item in {"G", "P"}) - 1)

            replacement = "A" if hydrophobic_count <= 2 else "L"



            score = 0.35

            if pro_cluster == 0:

                score += 0.65

            elif pro_cluster == 1:

                score += 0.2

            else:

                score -= 0.25 * pro_cluster

            if gly_pro_cluster <= 1:

                score += 0.3

            else:

                score -= 0.12 * gly_pro_cluster

            if hydrophobic_count <= 2:

                score += 0.2

            elif hydrophobic_count >= 4:

                score -= 0.15



            if score <= 0.95:

                continue



            candidates.append(

                {

                    "position": position,

                    "score": round(score, 3),

                    "replacement": replacement,

                    "pro_cluster": pro_cluster,

                    "gly_pro_cluster": gly_pro_cluster,

                    "hydrophobic_count": hydrophobic_count,

                }

            )



        candidates.sort(key=lambda item: (item["score"], -item["position"]), reverse=True)

        return candidates, total_prolines



    def condition(self, info: dict) -> float:

        sequence = str(info.get("sequence", "") or "").strip().upper()

        constraints = info.get("constraints") or {}

        structure_features = self._get_structure_features(info, stage="condition")

        if not structure_features:

            self._record_sequence_fallback(

                info,

                stage="condition",

                fallback_name="proline_rigidity_relief",

            )

            candidates, total_prolines = self._rank_sequence_fallback_candidates(sequence, constraints)

            candidate_coverage = len(candidates) / max(total_prolines, 1)

            raw_score = 0.0

            if total_prolines >= 1 and candidates:

                raw_score = (

                    candidates[0]["score"]

                    + 0.25 * min(len(candidates), 4)

                    + 1.45 * candidate_coverage

                )



            condition_score = _normalize_condition_signal(raw_score)

            self._record(

                "condition_features",

                "ranked proline relief opportunities with sequence-only fallback heuristics",

                {

                    "total_prolines": total_prolines,

                    "candidate_count": len(candidates),

                    "candidate_coverage": round(candidate_coverage, 3),

                    "top_candidates": candidates[:5],

                    "raw_condition_score": round(raw_score, 3),

                    "condition_score": round(condition_score, 3),

                },

            )

            self._record_sequence_fallback_condition_scoring(

                score_components={

                    "top_candidate_score": round(candidates[0]["score"], 3) if candidates else 0.0,

                    "candidate_count_bonus": round(0.25 * min(len(candidates), 4), 3),

                    "coverage_bonus": round(1.45 * candidate_coverage, 3),

                    "total_prolines": total_prolines,

                },

                raw_score=raw_score,

                condition_score=condition_score,

                top_candidate=candidates[0] if candidates else None,

            )

            return condition_score



        candidates, total_prolines = self._rank_candidates(sequence, constraints, structure_features)

        candidate_coverage = len(candidates) / max(total_prolines, 1)

        raw_score = 0.0

        if total_prolines >= 1 and candidates:

            raw_score = (

                candidates[0]["score"]

                + 0.3 * min(len(candidates), 4)

                + 2.1 * candidate_coverage

            )



        condition_score = _normalize_condition_signal(raw_score)

        self._record(

            "condition_features",

            "ranked structure-aware proline relief opportunities",

            {

                "total_prolines": total_prolines,

                "candidate_count": len(candidates),

                "candidate_coverage": round(candidate_coverage, 3),

                "top_candidates": candidates[:5],

                "raw_condition_score": round(raw_score, 3),

                "condition_score": round(condition_score, 3),

            },

        )

        self._record_condition_scoring(

            score_components={

                "top_candidate_score": round(candidates[0]["score"], 3) if candidates else 0.0,

                "candidate_count_bonus": round(0.3 * min(len(candidates), 4), 3),

                "coverage_bonus": round(2.1 * candidate_coverage, 3),

                "total_prolines": total_prolines,

            },

            raw_score=raw_score,

            condition_score=condition_score,

            top_candidate=candidates[0] if candidates else None,

        )

        return condition_score



    def action(self, info: dict, current_seq: str) -> list[dict]:

        sequence = str(current_seq or "").strip().upper()

        constraints = info.get("constraints") or {}

        allowed_types = {str(item) for item in constraints.get("allowed_mutation_types", [])}

        if allowed_types and "SUB" not in allowed_types:

            self._emit_noop(

                "action_guardrail",

                "substitutions are not allowed for this sample",

                allowed_mutation_types=sorted(allowed_types),

            )

            return []



        structure_features = self._get_structure_features(info, stage="action")

        if not structure_features:

            self._record_sequence_fallback(

                info,

                stage="action",

                fallback_name="proline_rigidity_relief",

            )

            candidates, _ = self._rank_sequence_fallback_candidates(sequence, constraints)

            if not candidates:

                self._emit_noop("candidate_filtering", "no proline candidates survived sequence-only fallback filtering")

                return []



            max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))

            selected = candidates[:max_mutations]

            self._record(

                "candidate_filtering",

                "retained proline candidates after sequence-only fallback filtering",

                {

                    "candidate_count": len(candidates),

                    "selection_rule": "prefer isolated prolines in small GP clusters when no structure is available",

                    "selected_preview": selected[:5],

                },

            )

            mutations = [

                {

                    "type": "SUB",

                    "parameters": {

                        "pos": candidate["position"],

                        "from": "P",

                        "to": candidate["replacement"],

                    },

                    "reason": (

                        "sequence-only proline relief fallback, "

                        f"gly_pro_cluster={candidate['gly_pro_cluster']}, "

                        f"hydrophobic_count={candidate['hydrophobic_count']}, "

                        f"score={candidate['score']:.2f}"

                    ),

                }

                for candidate in selected

            ]

            self._record(

                "action_ranking",

                "selected proline substitutions with sequence-only fallback",

                {

                    "max_mutations": max_mutations,

                    "selected_candidates": selected,

                    "selection_rule": "take the highest sequence-only proline relief scores",

                },

            )

            self._record_sequence_fallback_mutation_emit(

                mutations,

                decision_rule="emit top-ranked sequence-only proline substitutions up to max_mutations",

            )

            return mutations



        candidates, _ = self._rank_candidates(sequence, constraints, structure_features)

        if not candidates:

            self._emit_noop("candidate_filtering", "no proline candidates survived structure-aware filtering")

            return []



        max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))

        selected = candidates[:max_mutations]

        self._record(

            "candidate_filtering",

            "retained isolated proline candidates after structure-aware filtering",

            {

                "candidate_count": len(candidates),

                "selection_rule": "prefer isolated low-contact prolines with elevated backbone bfactor",

                "selected_preview": selected[:5],

            },

        )

        mutations = [

            {

                "type": "SUB",

                "parameters": {

                    "pos": candidate["position"],

                    "from": "P",

                    "to": candidate["replacement"],

                },

                "reason": (

                    "structure-aware proline relief, "

                    f"contact_count={candidate['contact_count']}, "

                    f"backbone_bfactor={candidate['backbone_bfactor']:.1f}, "

                    f"gly_pro_cluster={candidate['gly_pro_cluster']}, "

                    f"score={candidate['score']:.2f}"

                ),

            }

            for candidate in selected

        ]

        self._record(

            "action_ranking",

            "selected proline rigidity-relief substitutions",

            {

                "max_mutations": max_mutations,

                "selected_candidates": selected,

                "selection_rule": "take the highest composite proline relief scores and preserve conservative replacements",

            },

        )

        self._record_mutation_emit(

            mutations,

            decision_rule="emit top-ranked proline relief substitutions up to max_mutations",

        )

        return mutations





class StrategyPolarAcidicSwap(_StructureAwareSupport):

    _REPLACEMENT_MAP = {

        "D": "E",

        "E": "Q",

        "N": "D",

        "Q": "E",

        "S": "T",

        "T": "S",

    }

    _TARGETABLE = set(_REPLACEMENT_MAP)



    def __init__(self):

        self.mechanism = (

            "Apply conservative polar or acidic swaps at low-contact residues that sit "

            "inside small spatial polar clusters in the wild-type structure. "

            "If no structure is available, fall back to sequence-only local polar-cluster heuristics."

        )



    def _rank_candidates(self, sequence: str, constraints: dict, structure_features: dict) -> tuple[list[dict], int]:

        protected = self._protected_positions(constraints)

        targetable_count = sum(1 for aa in sequence if aa in self._TARGETABLE)

        positions = structure_features["positions"]

        candidates: list[dict] = []



        for position, aa in enumerate(sequence, start=1):

            if aa not in self._TARGETABLE or position in protected:

                continue

            residue = positions.get(position)

            if residue is None:

                continue



            nearby_positions = residue.get("nearby_positions", [])

            spatial_cluster = sum(

                1

                for neighbor_position in nearby_positions

                if 1 <= neighbor_position <= len(sequence) and sequence[neighbor_position - 1] in self._TARGETABLE

            )

            same_family_cluster = sum(

                1

                for neighbor_position in nearby_positions

                if 1 <= neighbor_position <= len(sequence) and sequence[neighbor_position - 1] in {aa, self._REPLACEMENT_MAP[aa]}

            )

            contact_count = residue["contact_count"]

            backbone_bfactor = float(residue.get("backbone_bfactor") or 0.0)



            score = 0.25 * min(spatial_cluster, 5)

            if same_family_cluster >= 1:

                score += 0.25

            if contact_count <= 8:

                score += 0.75

            elif contact_count <= 11:

                score += 0.3

            else:

                score -= 0.55

            if backbone_bfactor >= 65.0:

                score += 0.35

            elif backbone_bfactor < 45.0:

                score -= 0.25



            if spatial_cluster < 2 or score <= 0.95:

                continue



            candidates.append(

                {

                    "position": position,

                    "score": round(score, 3),

                    "from": aa,

                    "to": self._REPLACEMENT_MAP[aa],

                    "contact_count": contact_count,

                    "backbone_bfactor": round(backbone_bfactor, 3),

                    "spatial_cluster": spatial_cluster,

                    "same_family_cluster": same_family_cluster,

                }

            )



        candidates.sort(key=lambda item: (item["score"], -item["position"]), reverse=True)

        return candidates, targetable_count



    def _rank_sequence_fallback_candidates(self, sequence: str, constraints: dict) -> tuple[list[dict], int]:

        protected = self._protected_positions(constraints)

        targetable_count = sum(1 for aa in sequence if aa in self._TARGETABLE)

        candidates: list[dict] = []



        for position, aa in enumerate(sequence, start=1):

            if aa not in self._TARGETABLE or position in protected:

                continue



            window = self._window(sequence, position, radius=3)

            local_cluster = max(0, sum(1 for item in window if item in self._TARGETABLE) - 1)

            same_family_cluster = max(0, sum(1 for item in window if item in {aa, self._REPLACEMENT_MAP[aa]}) - 1)

            hydrophobic_count = sum(1 for item in window if item in "AVLIMFWYC")



            score = 0.2 * min(local_cluster, 5)

            if same_family_cluster >= 1:

                score += 0.25

            if hydrophobic_count <= 2:

                score += 0.25

            elif hydrophobic_count >= 5:

                score -= 0.2

            if aa in {"D", "E"}:

                score += 0.15



            if local_cluster < 2 or score <= 0.95:

                continue



            candidates.append(

                {

                    "position": position,

                    "score": round(score, 3),

                    "from": aa,

                    "to": self._REPLACEMENT_MAP[aa],

                    "local_cluster": local_cluster,

                    "same_family_cluster": same_family_cluster,

                    "hydrophobic_count": hydrophobic_count,

                }

            )



        candidates.sort(key=lambda item: (item["score"], -item["position"]), reverse=True)

        return candidates, targetable_count



    def condition(self, info: dict) -> float:

        sequence = str(info.get("sequence", "") or "").strip().upper()

        constraints = info.get("constraints") or {}

        structure_features = self._get_structure_features(info, stage="condition")

        if not structure_features:

            self._record_sequence_fallback(

                info,

                stage="condition",

                fallback_name="polar_acidic_swap",

            )

            candidates, targetable_count = self._rank_sequence_fallback_candidates(sequence, constraints)

            candidate_coverage = len(candidates) / max(targetable_count, 1)

            raw_score = 0.0

            if targetable_count >= 1 and candidates:

                raw_score = (

                    candidates[0]["score"]

                    + 0.2 * min(len(candidates), 4)

                    + 1.35 * candidate_coverage

                )



            condition_score = _normalize_condition_signal(raw_score)

            self._record(

                "condition_features",

                "ranked polar or acidic swap opportunities with sequence-only fallback heuristics",

                {

                    "targetable_count": targetable_count,

                    "candidate_count": len(candidates),

                    "candidate_coverage": round(candidate_coverage, 3),

                    "top_candidates": candidates[:5],

                    "raw_condition_score": round(raw_score, 3),

                    "condition_score": round(condition_score, 3),

                },

            )

            self._record_sequence_fallback_condition_scoring(

                score_components={

                    "top_candidate_score": round(candidates[0]["score"], 3) if candidates else 0.0,

                    "candidate_count_bonus": round(0.2 * min(len(candidates), 4), 3),

                    "coverage_bonus": round(1.35 * candidate_coverage, 3),

                    "targetable_count": targetable_count,

                },

                raw_score=raw_score,

                condition_score=condition_score,

                top_candidate=candidates[0] if candidates else None,

            )

            return condition_score



        candidates, targetable_count = self._rank_candidates(sequence, constraints, structure_features)

        candidate_coverage = len(candidates) / max(targetable_count, 1)

        raw_score = 0.0

        if targetable_count >= 1 and candidates:

            raw_score = (

                candidates[0]["score"]

                + 0.25 * min(len(candidates), 4)

                + 1.9 * candidate_coverage

            )



        condition_score = _normalize_condition_signal(raw_score)

        self._record(

            "condition_features",

            "ranked structure-aware polar or acidic swap opportunities",

            {

                "targetable_count": targetable_count,

                "candidate_count": len(candidates),

                "candidate_coverage": round(candidate_coverage, 3),

                "top_candidates": candidates[:5],

                "raw_condition_score": round(raw_score, 3),

                "condition_score": round(condition_score, 3),

            },

        )

        self._record_condition_scoring(

            score_components={

                "top_candidate_score": round(candidates[0]["score"], 3) if candidates else 0.0,

                "candidate_count_bonus": round(0.25 * min(len(candidates), 4), 3),

                "coverage_bonus": round(1.9 * candidate_coverage, 3),

                "targetable_count": targetable_count,

            },

            raw_score=raw_score,

            condition_score=condition_score,

            top_candidate=candidates[0] if candidates else None,

        )

        return condition_score



    def action(self, info: dict, current_seq: str) -> list[dict]:

        sequence = str(current_seq or "").strip().upper()

        constraints = info.get("constraints") or {}

        allowed_types = {str(item) for item in constraints.get("allowed_mutation_types", [])}

        if allowed_types and "SUB" not in allowed_types:

            self._emit_noop(

                "action_guardrail",

                "substitutions are not allowed for this sample",

                allowed_mutation_types=sorted(allowed_types),

            )

            return []



        structure_features = self._get_structure_features(info, stage="action")

        if not structure_features:

            self._record_sequence_fallback(

                info,

                stage="action",

                fallback_name="polar_acidic_swap",

            )

            candidates, _ = self._rank_sequence_fallback_candidates(sequence, constraints)

            if not candidates:

                self._emit_noop("candidate_filtering", "no polar or acidic candidates survived sequence-only fallback filtering")

                return []



            max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))

            selected = candidates[:max_mutations]

            self._record(

                "candidate_filtering",

                "retained polar or acidic candidates after sequence-only fallback filtering",

                {

                    "candidate_count": len(candidates),

                    "selection_rule": "prefer local polar clusters with conservative family swaps when no structure is available",

                    "selected_preview": selected[:5],

                },

            )

            mutations = [

                {

                    "type": "SUB",

                    "parameters": {

                        "pos": candidate["position"],

                        "from": candidate["from"],

                        "to": candidate["to"],

                    },

                    "reason": (

                        "sequence-only polar acidic swap fallback, "

                        f"local_cluster={candidate['local_cluster']}, "

                        f"same_family_cluster={candidate['same_family_cluster']}, "

                        f"score={candidate['score']:.2f}"

                    ),

                }

                for candidate in selected

            ]

            self._record(

                "action_ranking",

                "selected polar or acidic substitutions with sequence-only fallback",

                {

                    "max_mutations": max_mutations,

                    "selected_candidates": selected,

                    "selection_rule": "take the highest local-cluster sequence-only polar scores",

                },

            )

            self._record_sequence_fallback_mutation_emit(

                mutations,

                decision_rule="emit top-ranked sequence-only polar or acidic swaps up to max_mutations",

            )

            return mutations



        candidates, _ = self._rank_candidates(sequence, constraints, structure_features)

        if not candidates:

            self._emit_noop("candidate_filtering", "no polar or acidic candidates survived structure-aware filtering")

            return []



        max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))

        selected = candidates[:max_mutations]

        self._record(

            "candidate_filtering",

            "retained polar or acidic candidates after structure-aware filtering",

            {

                "candidate_count": len(candidates),

                "selection_rule": "prefer low-contact residues inside spatial polar clusters with conservative family swaps",

                "selected_preview": selected[:5],

            },

        )

        mutations = [

            {

                "type": "SUB",

                "parameters": {

                    "pos": candidate["position"],

                    "from": candidate["from"],

                    "to": candidate["to"],

                },

                "reason": (

                    "structure-aware polar acidic swap, "

                    f"contact_count={candidate['contact_count']}, "

                    f"spatial_cluster={candidate['spatial_cluster']}, "

                    f"same_family_cluster={candidate['same_family_cluster']}, "

                    f"score={candidate['score']:.2f}"

                ),

            }

            for candidate in selected

        ]

        self._record(

            "action_ranking",

            "selected structure-aware polar or acidic substitutions",

            {

                "max_mutations": max_mutations,

                "selected_candidates": selected,

                "selection_rule": "take the highest spatial-cluster polar/acidic scores up to max_mutations",

            },

        )

        self._record_mutation_emit(

            mutations,

            decision_rule="emit top-ranked polar or acidic swaps up to max_mutations",

        )

        return mutations





class StrategyCorePackingRescue(_StructureAwareSupport):

    _TARGETABLE = set("GASTNQDEHC")
    _HYDROPHOBIC = set("AVLIMFWYC")
    _AROMATIC = set("FWYH")
    _REPLACEMENT_MAP = {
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

    def __init__(self):

        self.mechanism = (

            "Target high-contact positions that appear under-packed for their local environment "

            "and strengthen core packing with conservative hydrophobic substitutions. "

            "If no structure is available, fall back to sequence-only hydrophobic-neighborhood heuristics."

        )

    def _pick_replacement(self, aa: str, hydrophobic_neighbors: int) -> str:

        if aa in {"A", "S", "T"} and hydrophobic_neighbors >= 5:

            return "I"

        return self._REPLACEMENT_MAP.get(aa, "L")

    def _select_diverse_candidates(self, candidates: list[dict], max_mutations: int, *, min_gap: int = 4) -> list[dict]:

        selected: list[dict] = []

        for candidate in candidates:

            position = int(candidate["position"])

            if any(abs(position - int(item["position"])) < min_gap for item in selected):

                continue

            selected.append(candidate)

            if len(selected) >= max(1, int(max_mutations)):

                break

        return selected

    def _rank_candidates(self, sequence: str, constraints: dict, structure_features: dict) -> tuple[list[dict], int]:

        protected = self._protected_positions(constraints)

        targetable_count = sum(1 for aa in sequence if aa in self._TARGETABLE)

        positions = structure_features["positions"]

        candidates: list[dict] = []

        for position, aa in enumerate(sequence, start=1):

            if aa not in self._TARGETABLE or position in protected:

                continue

            residue = positions.get(position)

            if residue is None:

                continue

            nearby_positions = residue.get("nearby_positions", [])

            hydrophobic_neighbors = sum(

                1

                for neighbor_position in nearby_positions

                if 1 <= neighbor_position <= len(sequence) and sequence[neighbor_position - 1] in self._HYDROPHOBIC

            )

            aromatic_neighbors = sum(

                1

                for neighbor_position in nearby_positions

                if 1 <= neighbor_position <= len(sequence) and sequence[neighbor_position - 1] in self._AROMATIC

            )

            contact_count = int(residue["contact_count"])

            backbone_bfactor = float(residue.get("backbone_bfactor") or 0.0)

            terminal_distance = min(position - 1, len(sequence) - position)

            replacement = self._pick_replacement(aa, hydrophobic_neighbors)

            score = 0.0

            if contact_count >= 12:

                score += 1.0

            elif contact_count >= 9:

                score += 0.45

            else:

                score -= 0.45

            score += 0.18 * min(hydrophobic_neighbors, 5)

            score += 0.1 * min(aromatic_neighbors, 2)

            if backbone_bfactor <= 45.0:

                score += 0.4

            elif backbone_bfactor <= 60.0:

                score += 0.15

            else:

                score -= 0.3

            if terminal_distance <= 4:

                score -= 0.25

            if aa in {"G", "A", "S"}:

                score += 0.2

            elif aa in {"D", "E", "N", "Q"}:

                score += 0.1

            if hydrophobic_neighbors < 3 or score <= 1.0:

                continue

            candidates.append(

                {

                    "position": position,

                    "score": round(score, 3),

                    "from": aa,

                    "to": replacement,

                    "contact_count": contact_count,

                    "backbone_bfactor": round(backbone_bfactor, 3),

                    "hydrophobic_neighbors": hydrophobic_neighbors,

                    "aromatic_neighbors": aromatic_neighbors,

                    "terminal_distance": terminal_distance,

                }

            )

        candidates.sort(key=lambda item: (item["score"], -item["position"]), reverse=True)

        return candidates, targetable_count

    def _rank_sequence_fallback_candidates(self, sequence: str, constraints: dict) -> tuple[list[dict], int]:

        protected = self._protected_positions(constraints)

        targetable_count = sum(1 for aa in sequence if aa in self._TARGETABLE)

        candidates: list[dict] = []

        for position, aa in enumerate(sequence, start=1):

            if aa not in self._TARGETABLE or position in protected:

                continue

            window = self._window(sequence, position, radius=3)

            hydrophobic_count = sum(1 for item in window if item in self._HYDROPHOBIC)

            aromatic_count = sum(1 for item in window if item in self._AROMATIC)

            terminal_distance = min(position - 1, len(sequence) - position)

            replacement = self._pick_replacement(aa, hydrophobic_count)

            score = 0.2

            score += 0.22 * min(hydrophobic_count, 6)

            score += 0.1 * min(aromatic_count, 3)

            if terminal_distance >= 5:

                score += 0.2

            elif terminal_distance <= 2:

                score -= 0.2

            if aa in {"G", "A", "S"}:

                score += 0.2

            elif aa in {"D", "E", "N", "Q"}:

                score += 0.1

            if hydrophobic_count < 3 or score <= 1.0:

                continue

            candidates.append(

                {

                    "position": position,

                    "score": round(score, 3),

                    "from": aa,

                    "to": replacement,

                    "hydrophobic_count": hydrophobic_count,

                    "aromatic_count": aromatic_count,

                    "terminal_distance": terminal_distance,

                }

            )

        candidates.sort(key=lambda item: (item["score"], -item["position"]), reverse=True)

        return candidates, targetable_count

    def condition(self, info: dict) -> float:

        sequence = str(info.get("sequence", "") or "").strip().upper()

        constraints = info.get("constraints") or {}

        structure_features = self._get_structure_features(info, stage="condition")

        if not structure_features:

            self._record_sequence_fallback(

                info,

                stage="condition",

                fallback_name="core_packing_rescue",

            )

            candidates, targetable_count = self._rank_sequence_fallback_candidates(sequence, constraints)

            candidate_coverage = len(candidates) / max(targetable_count, 1)

            raw_score = 0.0

            if targetable_count >= 1 and candidates:

                raw_score = (

                    candidates[0]["score"]

                    + 0.25 * min(len(candidates), 4)

                    + 1.7 * candidate_coverage

                )

            condition_score = _normalize_condition_signal(raw_score)

            self._record(

                "condition_features",

                "ranked core-packing rescue opportunities with sequence-only fallback heuristics",

                {

                    "targetable_count": targetable_count,

                    "candidate_count": len(candidates),

                    "candidate_coverage": round(candidate_coverage, 3),

                    "top_candidates": candidates[:5],

                    "raw_condition_score": round(raw_score, 3),

                    "condition_score": round(condition_score, 3),

                },

            )

            self._record_sequence_fallback_condition_scoring(

                score_components={

                    "top_candidate_score": round(candidates[0]["score"], 3) if candidates else 0.0,

                    "candidate_count_bonus": round(0.25 * min(len(candidates), 4), 3),

                    "coverage_bonus": round(1.7 * candidate_coverage, 3),

                    "targetable_count": targetable_count,

                },

                raw_score=raw_score,

                condition_score=condition_score,

                top_candidate=candidates[0] if candidates else None,

            )

            return condition_score

        candidates, targetable_count = self._rank_candidates(sequence, constraints, structure_features)

        candidate_coverage = len(candidates) / max(targetable_count, 1)

        raw_score = 0.0

        if targetable_count >= 1 and candidates:

            raw_score = (

                candidates[0]["score"]

                + 0.3 * min(len(candidates), 4)

                + 2.15 * candidate_coverage

            )

        condition_score = _normalize_condition_signal(raw_score)

        self._record(

            "condition_features",

            "ranked structure-aware core-packing rescue opportunities",

            {

                "targetable_count": targetable_count,

                "candidate_count": len(candidates),

                "candidate_coverage": round(candidate_coverage, 3),

                "top_candidates": candidates[:5],

                "raw_condition_score": round(raw_score, 3),

                "condition_score": round(condition_score, 3),

            },

        )

        self._record_condition_scoring(

            score_components={

                "top_candidate_score": round(candidates[0]["score"], 3) if candidates else 0.0,

                "candidate_count_bonus": round(0.3 * min(len(candidates), 4), 3),

                "coverage_bonus": round(2.15 * candidate_coverage, 3),

                "targetable_count": targetable_count,

            },

            raw_score=raw_score,

            condition_score=condition_score,

            top_candidate=candidates[0] if candidates else None,

        )

        return condition_score

    def action(self, info: dict, current_seq: str) -> list[dict]:

        sequence = str(current_seq or "").strip().upper()

        constraints = info.get("constraints") or {}

        allowed_types = {str(item) for item in constraints.get("allowed_mutation_types", [])}

        if allowed_types and "SUB" not in allowed_types:

            self._emit_noop(

                "action_guardrail",

                "substitutions are not allowed for this sample",

                allowed_mutation_types=sorted(allowed_types),

            )

            return []

        structure_features = self._get_structure_features(info, stage="action")

        if not structure_features:

            self._record_sequence_fallback(

                info,

                stage="action",

                fallback_name="core_packing_rescue",

            )

            candidates, _ = self._rank_sequence_fallback_candidates(sequence, constraints)

            if not candidates:

                self._emit_noop("candidate_filtering", "no core-packing candidates survived sequence-only fallback filtering")

                return []

            max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))

            selected = self._select_diverse_candidates(candidates, max_mutations)

            self._record(

                "candidate_filtering",

                "retained core-packing candidates after sequence-only fallback filtering",

                {

                    "candidate_count": len(candidates),

                    "selection_rule": "prefer hydrophobic neighborhoods with conservative packing substitutions when no structure is available",

                    "selected_preview": selected[:5],

                },

            )

            mutations = [

                {

                    "type": "SUB",

                    "parameters": {

                        "pos": candidate["position"],

                        "from": candidate["from"],

                        "to": candidate["to"],

                    },

                    "reason": (

                        "sequence-only core packing rescue fallback, "

                        f"hydrophobic_count={candidate['hydrophobic_count']}, "

                        f"aromatic_count={candidate['aromatic_count']}, "

                        f"score={candidate['score']:.2f}"

                    ),

                }

                for candidate in selected

            ]

            self._record(

                "action_ranking",

                "selected core-packing substitutions with sequence-only fallback",

                {

                    "max_mutations": max_mutations,

                    "selected_candidates": selected,

                    "selection_rule": "spread top hydrophobic-neighborhood packing candidates across the sequence",

                },

            )

            self._record_sequence_fallback_mutation_emit(

                mutations,

                decision_rule="emit top-ranked sequence-only core-packing substitutions up to max_mutations with spacing",

            )

            return mutations

        candidates, _ = self._rank_candidates(sequence, constraints, structure_features)

        if not candidates:

            self._emit_noop("candidate_filtering", "no core-packing candidates survived structure-aware filtering")

            return []

        max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))

        selected = self._select_diverse_candidates(candidates, max_mutations)

        self._record(

            "candidate_filtering",

            "retained core-packing candidates after structure-aware filtering",

            {

                "candidate_count": len(candidates),

                "selection_rule": "prefer high-contact low-bfactor under-packed residues and distribute edits across the sequence",

                "selected_preview": selected[:5],

            },

        )

        mutations = [

            {

                "type": "SUB",

                "parameters": {

                    "pos": candidate["position"],

                    "from": candidate["from"],

                    "to": candidate["to"],

                },

                "reason": (

                    "structure-aware core packing rescue, "

                    f"contact_count={candidate['contact_count']}, "

                    f"hydrophobic_neighbors={candidate['hydrophobic_neighbors']}, "

                    f"backbone_bfactor={candidate['backbone_bfactor']:.1f}, "

                    f"score={candidate['score']:.2f}"

                ),

            }

            for candidate in selected

        ]

        self._record(

            "action_ranking",

            "selected structure-aware core-packing substitutions",

            {

                "max_mutations": max_mutations,

                "selected_candidates": selected,

                "selection_rule": "spread top composite core-packing scores across distinct sites",

            },

        )

        self._record_mutation_emit(

            mutations,

            decision_rule="emit spaced top-ranked core-packing substitutions up to max_mutations",

        )

        return mutations



class StrategyLoopMicroIndelStabilizer(_StructureAwareSupport):

    _FLEXIBLE = set("GSPNQDEKRT")
    _SUB_REPLACEMENT_MAP = {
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

    def __init__(self):

        self.mechanism = (

            "Target low-contact flexible loop or terminus residues and express small loop-shaping edits "

            "through deletion, insertion, or conservative substitution. "

            "If no structure is available, fall back to sequence-only flexible-cluster heuristics."

        )

    def _select_diverse_candidates(self, candidates: list[dict], max_mutations: int, *, min_gap: int = 3) -> list[dict]:

        selected: list[dict] = []

        for candidate in candidates:

            position = int(candidate["position"])

            if any(abs(position - int(item["position"])) < min_gap for item in selected):

                continue

            selected.append(candidate)

            if len(selected) >= max(1, int(max_mutations)):

                break

        return selected

    def _insertion_seq(self, aa: str, flexible_cluster: int, terminal_distance: int) -> str:

        if aa != "P" and (flexible_cluster >= 3 or terminal_distance <= 1):

            return "P"

        if aa in {"D", "E", "N", "Q"}:

            return "A"

        return "G"

    def _targetable_site_count(self, sequence: str) -> int:

        return sum(

            1

            for position, aa in enumerate(sequence, start=1)

            if aa in self._FLEXIBLE or min(position - 1, len(sequence) - position) <= 2

        )

    def _rank_candidates(self, sequence: str, constraints: dict, structure_features: dict) -> tuple[list[dict], int]:

        protected = self._protected_positions(constraints)

        targetable_count = self._targetable_site_count(sequence)

        positions = structure_features["positions"]

        candidates: list[dict] = []

        for position, aa in enumerate(sequence, start=1):

            terminal_distance = min(position - 1, len(sequence) - position)

            if (aa not in self._FLEXIBLE and terminal_distance > 2) or position in protected:

                continue

            residue = positions.get(position)

            if residue is None:

                continue

            window = self._window(sequence, position, radius=2)

            flexible_cluster = max(0, sum(1 for item in window if item in self._FLEXIBLE) - 1)

            contact_count = int(residue["contact_count"])

            backbone_bfactor = float(residue.get("backbone_bfactor") or 0.0)

            sub_to = self._SUB_REPLACEMENT_MAP.get(aa, "A")

            ins_seq = self._insertion_seq(aa, flexible_cluster, terminal_distance)

            score = 0.0

            if contact_count <= 6:

                score += 0.9

            elif contact_count <= 9:

                score += 0.4

            else:

                score -= 0.45

            if backbone_bfactor >= 68.0:

                score += 0.45

            elif backbone_bfactor >= 55.0:

                score += 0.2

            else:

                score -= 0.2

            score += 0.14 * min(flexible_cluster, 4)

            if terminal_distance == 0:

                score += 0.35

            elif terminal_distance <= 2:

                score += 0.15

            if aa in {"G", "S", "N", "Q"}:

                score += 0.15

            if score <= 0.95:

                continue

            delete_score = score + (0.18 if aa in {"G", "S", "N", "Q"} else 0.0) + (0.12 if terminal_distance <= 1 else 0.0)

            insert_score = score - 0.05 + (0.18 if aa != "P" and flexible_cluster >= 2 else 0.0)

            sub_score = score - 0.15

            candidates.append(

                {

                    "position": position,

                    "score": round(score, 3),

                    "aa": aa,

                    "sub_to": sub_to,

                    "ins_seq": ins_seq,

                    "contact_count": contact_count,

                    "backbone_bfactor": round(backbone_bfactor, 3),

                    "flexible_cluster": flexible_cluster,

                    "terminal_distance": terminal_distance,

                    "delete_score": round(delete_score, 3),

                    "insert_score": round(insert_score, 3),

                    "sub_score": round(sub_score, 3),

                }

            )

        candidates.sort(key=lambda item: (item["score"], -item["position"]), reverse=True)

        return candidates, targetable_count

    def _rank_sequence_fallback_candidates(self, sequence: str, constraints: dict) -> tuple[list[dict], int]:

        protected = self._protected_positions(constraints)

        targetable_count = self._targetable_site_count(sequence)

        candidates: list[dict] = []

        for position, aa in enumerate(sequence, start=1):

            terminal_distance = min(position - 1, len(sequence) - position)

            if (aa not in self._FLEXIBLE and terminal_distance > 2) or position in protected:

                continue

            window = self._window(sequence, position, radius=2)

            flexible_cluster = max(0, sum(1 for item in window if item in self._FLEXIBLE) - 1)

            sub_to = self._SUB_REPLACEMENT_MAP.get(aa, "A")

            ins_seq = self._insertion_seq(aa, flexible_cluster, terminal_distance)

            score = 0.25

            score += 0.25 * min(flexible_cluster, 4)

            if terminal_distance == 0:

                score += 0.65

            elif terminal_distance == 1:

                score += 0.3

            elif terminal_distance <= 3:

                score += 0.12

            if aa in {"G", "S", "N", "Q"}:

                score += 0.15

            elif aa == "P":

                score -= 0.1

            if score <= 1.0:

                continue

            delete_score = score + (0.2 if terminal_distance <= 1 else 0.0) + (0.12 if aa in {"G", "S", "N", "Q"} else 0.0)

            insert_score = score - 0.02 + (0.15 if aa != "P" and flexible_cluster >= 2 else 0.0)

            sub_score = score - 0.18

            candidates.append(

                {

                    "position": position,

                    "score": round(score, 3),

                    "aa": aa,

                    "sub_to": sub_to,

                    "ins_seq": ins_seq,

                    "flexible_cluster": flexible_cluster,

                    "terminal_distance": terminal_distance,

                    "delete_score": round(delete_score, 3),

                    "insert_score": round(insert_score, 3),

                    "sub_score": round(sub_score, 3),

                }

            )

        candidates.sort(key=lambda item: (item["score"], -item["position"]), reverse=True)

        return candidates, targetable_count

    def _choose_operator(self, candidate: dict, allowed_types: set[str], used_types: set[str]) -> str | None:

        scored_types = [

            ("DEL", float(candidate["delete_score"])),

            ("INS", float(candidate["insert_score"])),

            ("SUB", float(candidate["sub_score"])),

        ]

        allowed_scored = [item for item in scored_types if item[0] in allowed_types]

        if not allowed_scored:

            return None

        unseen_scored = [item for item in allowed_scored if item[0] not in used_types]

        ranked = unseen_scored or allowed_scored

        type_priority = {"DEL": 3, "INS": 2, "SUB": 1}

        return max(ranked, key=lambda item: (item[1], type_priority.get(item[0], 0)))[0]

    def _build_mutation(self, candidate: dict, operator: str) -> dict:

        position = int(candidate["position"])

        if operator == "DEL":

            return {

                "type": "DEL",

                "parameters": {"start": position, "end": position},

                "reason": (

                    "loop micro-indel stabilizer deletion, "

                    f"flexible_cluster={candidate['flexible_cluster']}, "

                    f"terminal_distance={candidate['terminal_distance']}, "

                    f"score={candidate['delete_score']:.2f}"

                ),

            }

        if operator == "INS":

            return {

                "type": "INS",

                "parameters": {"pos": position, "seq": candidate["ins_seq"]},

                "reason": (

                    "loop micro-indel stabilizer insertion, "

                    f"flexible_cluster={candidate['flexible_cluster']}, "

                    f"terminal_distance={candidate['terminal_distance']}, "

                    f"score={candidate['insert_score']:.2f}"

                ),

            }

        return {

            "type": "SUB",

            "parameters": {"pos": position, "from": candidate["aa"], "to": candidate["sub_to"]},

            "reason": (

                "loop micro-indel stabilizer conservative substitution, "

                f"flexible_cluster={candidate['flexible_cluster']}, "

                f"terminal_distance={candidate['terminal_distance']}, "

                f"score={candidate['sub_score']:.2f}"

            ),

        }

    def condition(self, info: dict) -> float:

        sequence = str(info.get("sequence", "") or "").strip().upper()

        constraints = info.get("constraints") or {}

        structure_features = self._get_structure_features(info, stage="condition")

        if not structure_features:

            self._record_sequence_fallback(

                info,

                stage="condition",

                fallback_name="loop_micro_indel_stabilizer",

            )

            candidates, targetable_count = self._rank_sequence_fallback_candidates(sequence, constraints)

            candidate_coverage = len(candidates) / max(targetable_count, 1)

            raw_score = 0.0

            if targetable_count >= 1 and candidates:

                raw_score = (

                    candidates[0]["score"]

                    + 0.25 * min(len(candidates), 4)

                    + 1.6 * candidate_coverage

                )

            condition_score = _normalize_condition_signal(raw_score)

            self._record(

                "condition_features",

                "ranked loop micro-indel stabilization opportunities with sequence-only fallback heuristics",

                {

                    "targetable_count": targetable_count,

                    "candidate_count": len(candidates),

                    "candidate_coverage": round(candidate_coverage, 3),

                    "top_candidates": candidates[:5],

                    "raw_condition_score": round(raw_score, 3),

                    "condition_score": round(condition_score, 3),

                },

            )

            self._record_sequence_fallback_condition_scoring(

                score_components={

                    "top_candidate_score": round(candidates[0]["score"], 3) if candidates else 0.0,

                    "candidate_count_bonus": round(0.25 * min(len(candidates), 4), 3),

                    "coverage_bonus": round(1.6 * candidate_coverage, 3),

                    "targetable_count": targetable_count,

                },

                raw_score=raw_score,

                condition_score=condition_score,

                top_candidate=candidates[0] if candidates else None,

            )

            return condition_score

        candidates, targetable_count = self._rank_candidates(sequence, constraints, structure_features)

        candidate_coverage = len(candidates) / max(targetable_count, 1)

        raw_score = 0.0

        if targetable_count >= 1 and candidates:

            raw_score = (

                candidates[0]["score"]

                + 0.3 * min(len(candidates), 4)

                + 2.0 * candidate_coverage

            )

        condition_score = _normalize_condition_signal(raw_score)

        self._record(

            "condition_features",

            "ranked structure-aware loop micro-indel stabilization opportunities",

            {

                "targetable_count": targetable_count,

                "candidate_count": len(candidates),

                "candidate_coverage": round(candidate_coverage, 3),

                "top_candidates": candidates[:5],

                "raw_condition_score": round(raw_score, 3),

                "condition_score": round(condition_score, 3),

            },

        )

        self._record_condition_scoring(

            score_components={

                "top_candidate_score": round(candidates[0]["score"], 3) if candidates else 0.0,

                "candidate_count_bonus": round(0.3 * min(len(candidates), 4), 3),

                "coverage_bonus": round(2.0 * candidate_coverage, 3),

                "targetable_count": targetable_count,

            },

            raw_score=raw_score,

            condition_score=condition_score,

            top_candidate=candidates[0] if candidates else None,

        )

        return condition_score

    def action(self, info: dict, current_seq: str) -> list[dict]:

        sequence = str(current_seq or "").strip().upper()

        constraints = info.get("constraints") or {}

        allowed_types = {str(item).strip().upper() for item in constraints.get("allowed_mutation_types", []) if str(item).strip()}

        if not allowed_types:

            allowed_types = {"SUB"}

        if not (allowed_types & {"SUB", "DEL", "INS"}):

            self._emit_noop(

                "action_guardrail",

                "no supported mutation operators are allowed for this sample",

                allowed_mutation_types=sorted(allowed_types),

            )

            return []

        structure_features = self._get_structure_features(info, stage="action")

        if not structure_features:

            self._record_sequence_fallback(

                info,

                stage="action",

                fallback_name="loop_micro_indel_stabilizer",

            )

            candidates, _ = self._rank_sequence_fallback_candidates(sequence, constraints)

            if not candidates:

                self._emit_noop("candidate_filtering", "no loop micro-indel candidates survived sequence-only fallback filtering")

                return []

            max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))

            selected = self._select_diverse_candidates(candidates, max_mutations)

            used_types: set[str] = set()

            chosen_operators: list[dict] = []

            mutations: list[dict] = []

            for candidate in selected:

                operator = self._choose_operator(candidate, allowed_types, used_types)

                if operator is None:

                    continue

                used_types.add(operator)

                chosen_operators.append({"position": candidate["position"], "operator": operator})

                mutations.append(self._build_mutation(candidate, operator))

            if not mutations:

                self._emit_noop("mutation_emit", "no loop micro-indel candidates could be expressed with the allowed operators")

                return []

            self._record(

                "candidate_filtering",

                "retained loop micro-indel candidates after sequence-only fallback filtering",

                {

                    "candidate_count": len(candidates),

                    "selection_rule": "prefer flexible clusters and termini when no structure is available",

                    "selected_preview": selected[:5],

                },

            )

            self._record(

                "action_ranking",

                "selected loop micro-indel edits with sequence-only fallback",

                {

                    "max_mutations": max_mutations,

                    "selected_candidates": selected,

                    "chosen_operators": chosen_operators,

                    "selection_rule": "spread flexible-cluster edits while favoring operator diversity",

                },

            )

            self._record_sequence_fallback_mutation_emit(

                mutations,

                decision_rule="emit spaced sequence-only loop edits up to max_mutations while reusing multiple operators when allowed",

            )

            return mutations

        candidates, _ = self._rank_candidates(sequence, constraints, structure_features)

        if not candidates:

            self._emit_noop("candidate_filtering", "no loop micro-indel candidates survived structure-aware filtering")

            return []

        max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))

        selected = self._select_diverse_candidates(candidates, max_mutations)

        used_types: set[str] = set()

        chosen_operators: list[dict] = []

        mutations: list[dict] = []

        for candidate in selected:

            operator = self._choose_operator(candidate, allowed_types, used_types)

            if operator is None:

                continue

            used_types.add(operator)

            chosen_operators.append({"position": candidate["position"], "operator": operator})

            mutations.append(self._build_mutation(candidate, operator))

        if not mutations:

            self._emit_noop("mutation_emit", "no loop micro-indel candidates could be expressed with the allowed operators")

            return []

        self._record(

            "candidate_filtering",

            "retained loop micro-indel candidates after structure-aware filtering",

            {

                "candidate_count": len(candidates),

                "selection_rule": "prefer low-contact flexible sites with elevated backbone motion and distribute edits across the sequence",

                "selected_preview": selected[:5],

            },

        )

        self._record(

            "action_ranking",

            "selected structure-aware loop micro-indel edits",

            {

                "max_mutations": max_mutations,

                "selected_candidates": selected,

                "chosen_operators": chosen_operators,

                "selection_rule": "spread top loop-shaping opportunities while favoring operator diversity",

            },

        )

        self._record_mutation_emit(

            mutations,

            decision_rule="emit spaced loop-shaping edits up to max_mutations while exploiting DEL/INS/SUB diversity",

        )

        return mutations



DEFAULT_BLOCK_CLASSES = [

    StrategyGlycineEntropyRelief,

    StrategyProlineRigidityRelief,

    StrategyPolarAcidicSwap,

    StrategyCorePackingRescue,

    StrategyLoopMicroIndelStabilizer,

]





def _render_default_block_source(block_cls: type) -> str:

    parts = [

        "from __future__ import annotations",

        inspect.getsource(_normalize_condition_signal),

        inspect.getsource(_distance_sq),

        inspect.getsource(_StructureAwareSupport),

        inspect.getsource(block_cls),

    ]

    return "\n\n\n".join(textwrap.dedent(part).strip() for part in parts if part).strip()





DEFAULT_BLOCK_SOURCES = [_render_default_block_source(block_cls) for block_cls in DEFAULT_BLOCK_CLASSES]
