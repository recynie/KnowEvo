from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from copy import deepcopy
from itertools import zip_longest
from pathlib import Path
from shutil import copyfile

from ..pl.revision_task_contract import (
    build_workspace_visible_input_payload,
    scrub_workspace_payload_for_task,
    scrub_workspace_structure_paths,
    task_allows_structure_artifact,
)
from ..pl.revision_workspace_schema import (
    build_provider_diagnostics,
    extract_compact_provider_extensions,
)


def workspace_text(text: str, workspace: Path) -> str:
    text = text.replace(str(workspace) + "/", "").replace(str(workspace.parents[2]) + "/", "<run>/")
    return re.sub(r"(?<![\w/:])/(?:home|Users)/[\w.-]+", "<home>", text)


def workspace_value(value, workspace: Path, key: str = ""):
    if isinstance(value, dict):
        return {
            name: workspace_value(item, workspace, str(name))
            for name, item in value.items()
            if str(name).lower() not in {"api_key", "access_token", "authorization", "password"}
        }
    if isinstance(value, (tuple, list)):
        return [workspace_value(item, workspace, key) for item in value]
    if isinstance(value, str):
        if key.endswith(("_path", "_dir", "_file")) and Path(value).is_absolute():
            path = Path(value)
            return path.relative_to(workspace).as_posix() if path.is_relative_to(workspace) else None
        return workspace_text(value, workspace)
    return value


def write_workspace_json(path: Path, data, workspace: Path) -> None:
    public = workspace_value(data, workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + path.name + ".tmp")
    temp.write_text(json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def run_file(run_dir: Path, name: str | None) -> Path | None:
    if not name:
        return None
    for candidate in (Path(name), run_dir / name):
        candidate = candidate.resolve()
        if candidate.is_relative_to(run_dir) and candidate.is_file():
            return candidate
    return None


def write_lineage(paths, run_dir: Path, lineage: dict) -> None:
    entries = []
    for number, original in enumerate(lineage.get("entries", []), 1):
        entry = dict(original)
        source = run_file(run_dir, entry.pop("analysis_path", None))
        if source:
            target = paths.revision_lineage_dir / f"{number:03d}.md"
            target.write_text(workspace_text(source.read_text(encoding="utf-8"), paths.workspace_dir), encoding="utf-8")
            entry["analysis_relpath"] = target.relative_to(paths.workspace_dir).as_posix()
        entries.append(entry)
    write_workspace_json(paths.revision_lineage_index_path, {**lineage, "entry_count": len(entries), "entries": entries}, paths.workspace_dir)


def export_case(paths, run_dir, binding, source, number, feedback):
    workspace = paths.workspace_dir
    case_id = f"{source}-{number:03d}"
    filename = case_id + ".json"
    detail_dir = paths.feedback_detail_dir if source == "feedback" else paths.auxiliary_feedback_detail_dir
    compact_dir = paths.feedback_dir if source == "feedback" else paths.auxiliary_feedback_dir
    report_dir = paths.report_feedback_dir if source == "feedback" else paths.report_auxiliary_dir

    detail = deepcopy(feedback)
    report = run_file(run_dir, detail.pop("report_path", None))
    if report:
        report_file = report_dir / (case_id + ".md")
        report_file.write_text(workspace_text(report.read_text(encoding="utf-8"), workspace), encoding="utf-8")
        detail["report_path"] = report_file.relative_to(workspace).as_posix()

    structure = detail.get("structure_artifact") or {}
    cache = run_file(run_dir, structure.pop("cache_path", None))
    structure_path = None
    if cache and task_allows_structure_artifact(binding):
        destination = paths.structures_dir / (case_id + ".pdb")
        if cache.suffix == ".gz":
            with gzip.open(cache, "rb") as file:
                destination.write_bytes(file.read())
        else:
            copyfile(cache, destination)
        structure_path = destination.relative_to(workspace).as_posix()
        structure["workspace_path"] = structure_path
    scrub_workspace_payload_for_task(detail, binding=binding)
    scrub_workspace_structure_paths(detail)
    detail["visible_input"] = build_workspace_visible_input_payload(
        payload=detail, binding=binding, structure_relpath=structure_path
    )

    detail_path = detail_dir / filename
    write_workspace_json(detail_path, detail, workspace)
    evaluation = detail.get("task_evaluation") or {}
    row = {
        "case_id": case_id,
        "source": source,
        "index": number,
        "sample_id": detail.get("sample_id"),
        "action_label": detail.get("action_label"),
        "condition_outcome": detail.get("condition_outcome"),
        "evaluation_success": detail.get("evaluation_success", evaluation.get("success")),
        "normalized_score_gain": detail.get("normalized_score_gain"),
        "score_delta": detail.get("score_delta", detail.get("ddg")),
        "detail_path": detail_path.relative_to(workspace).as_posix(),
        "case_path": (compact_dir / filename).relative_to(workspace).as_posix(),
    }
    compact = {**row, **{key: detail[key] for key in (
        "trajectory_digest", "feedback_text", "generator_error", "collision_error", "report_path",
        "proposed_mutations", "applied_mutations",
    ) if detail.get(key)}}
    compact.update(extract_compact_provider_extensions(detail, reward_backend=binding.reward_backend))
    write_workspace_json(compact_dir / filename, compact, workspace)
    return row


def write_cases(paths, request, binding) -> None:
    run_dir = Path(request.run_dir).resolve()
    groups = {}
    rows = []
    failures = []
    for source, cases in (("feedback", request.feedback_batch), ("auxiliary", request.auxiliary_rejected_feedbacks)):
        for index, case in enumerate(cases, 1):
            row = export_case(paths, run_dir, binding, source, index, case)
            rows.append(row)
            group = (source, row["condition_outcome"] or row["action_label"], row["evaluation_success"])
            groups.setdefault(group, []).append(row)
            if source == "feedback" and row["evaluation_success"] is False and case.get("condition_triggered"):
                failures.append(case)

    representatives = []
    for each in zip_longest(*groups.values()):
        representatives.extend(item for item in each if item is not None)
        if len(representatives) >= 8:
            break
    diagnostics = {
        "case_count": len(rows),
        "source_counts": dict(Counter(row["source"] for row in rows)),
        "action_counts": dict(Counter(row["action_label"] or "unknown" for row in rows)),
        "cohorts": [
            {"source": source, "outcome": outcome, "success": success, "count": len(members)}
            for (source, outcome, success), members in groups.items()
        ],
        **build_provider_diagnostics(reward_backend=binding.reward_backend, accepted_failures=failures),
    }
    write_workspace_json(paths.case_index_path, {"cases": rows}, paths.workspace_dir)
    write_workspace_json(paths.diagnostics_path, diagnostics, paths.workspace_dir)
    write_workspace_json(paths.representative_cases_path, {"cases": representatives[:8]}, paths.workspace_dir)
    write_lineage(paths, run_dir, request.revision_lineage_payload)
