"""Evaluate a frozen KnowEvo checkpoint on independent, ranked proposals."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from .code_block_runtime import SelectedBlockNode, build_context_program_source
from .multihop_flow import SingleHopFlow
from .nodes import (
    _build_sequence_reward_bundle_from_original_payload,
    _build_wild_type_bundle_from_original_profile,
    _release_wild_type_bundle,
    _submit_structure_request,
)


def write_json(path, result):
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as f:
        temp_path = Path(f.name)
        try:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def ranking_metrics(labels):
    """Compute pass@1, pass@3, pass@5, MRR, MAP, and NDCG@5 over top-5 binary hits."""
    hits = [rank for rank, hit in enumerate(labels[:5], 1) if hit]
    dcg = sum(1 / math.log2(rank + 1) for rank in hits)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, len(hits) + 1))
    return {
        "pass@1": int(1 in hits),
        "pass@3": int(any(rank <= 3 for rank in hits)),
        "pass@5": int(bool(hits)),
        "MRR": 1 / hits[0] if hits else 0.0,
        "MAP": sum(count / rank for count, rank in enumerate(hits, 1)) / len(hits) if hits else 0.0,
        "NDCG@5": dcg / ideal if ideal else 0.0,
    }


def _checkpoint_programs(run_dir, temp_dir, checkpoint):
    programs = []
    for spec in checkpoint["selected_block_nodes"]:
        block_id, nid = spec["block_id"], spec["block_nid"]
        source = (run_dir / "blocks" / str(block_id) / f"{nid}.py").read_text(encoding="utf-8")
        block = SelectedBlockNode(source=source, **spec)
        stats = checkpoint["metrics_by_block"][str(block_id)]
        if stats["block_nid"] != nid:
            raise ValueError(f"Inconsistent checkpoint for block {block_id}")
        path = temp_dir / f"block_{block_id}.py"
        path.write_text(build_context_program_source(
            [block], execution_mode="threshold", accept_threshold=checkpoint["accept_threshold"],
        ), encoding="utf-8")
        programs.append((float(stats["lcb_score"]), block, path))
    if not 1 <= len(programs) <= 5:
        raise ValueError("Expected one to five selected checkpoint blocks")
    return programs


async def _parent_bundle(runtime, record, sequence, state):
    args = dict(original_sequence=sequence, reward_backend=runtime.reward_backend, backend_state=state)
    if runtime.task_adapter.allows_wild_type_structure(runtime.backend_capability):
        # Use the same client that releases the materialized structure after all blocks finish.
        profile = await asyncio.wait_for(asyncio.wrap_future(_submit_structure_request(sequence)), timeout=500)
        bundle = _build_wild_type_bundle_from_original_profile(profile, release_after_use=False, **args)
        if bundle is None:
            raise ValueError(f"Missing baseline structure for held-out record {record['id']}")
    else:
        profile = await runtime.provider.score_sequence(sequence, record)
        bundle = _build_sequence_reward_bundle_from_original_payload(profile, **args)
    if not math.isfinite(runtime.provider.extract_score(profile)):
        _release_wild_type_bundle(dict(bundle, release_after_use=True))
        raise ValueError(f"Non-finite baseline for held-out record {record['id']}")
    return bundle


async def evaluate_checkpoint(run_dir, heldout, runtime, split, *, checkpoint_path=None, output_path=None):
    checkpoint_path = checkpoint_path or run_dir / "best_candidate.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    cases = []
    excluded = []
    totals = dict.fromkeys(ranking_metrics([]), 0.0)
    backend = runtime.reward_backend
    state = runtime.provider.describe_backend_state()
    with TemporaryDirectory() as temp_dir:
        programs = _checkpoint_programs(run_dir, Path(temp_dir), checkpoint)
        for record, sequence in heldout:
            sample_id = record["id"]
            sequence = sequence.strip().upper()
            try:
                runtime.provider.validate_input(sequence, record)
            except ValueError as exc:
                excluded.append({"id": sample_id, "reason": str(exc)})
                continue

            bundle = await _parent_bundle(runtime, record, sequence, state)
            candidates = []
            skipped = []
            try:
                for lcb, block, path in programs:
                    shared = {
                        "seq": sequence, "protein_data": dict(record), "task_type": runtime.task_type,
                        "reward_backend": backend, "_resolved_task_runtime": runtime,
                        "prefetched_wild_type_bundle": bundle, "generator_mode": "code",
                        "generator_program_path": str(path),
                    }
                    outcome = await SingleHopFlow().run_async(shared)
                    trace = next(iter(shared.get("block_execution_trace") or []), {})
                    row = {
                        "block_id": block.block_id, "node": block.block_nid, "lcb": lcb,
                        "condition_score": float(trace.get("condition_score") or 0.0),
                    }
                    if not shared.get("applied_mutation_json"):
                        row["reason"] = shared.get("generator_error") or trace.get("error") or "no applicable proposal"
                        skipped.append(row)
                        continue
                    row["success"] = outcome == "task_improved"
                    row["score_gain"] = shared.get("normalized_score_gain")
                    if row["score_gain"] is not None and not math.isfinite(row["score_gain"]):
                        row["score_gain"] = None
                    if outcome == "error_calculation_failed":
                        row["error"] = str(shared.get("reward_error") or outcome)
                    candidates.append(row)
            finally:
                _release_wild_type_bundle(dict(bundle, release_after_use=True))
            candidates.sort(key=lambda r: (-r["lcb"], -r["condition_score"], r["block_id"]))
            metrics = ranking_metrics([row["success"] for row in candidates])
            for key, value in metrics.items():
                totals[key] += value
            cases.append({"id": sample_id, "candidates": candidates, "skipped_blocks": skipped, "metrics": metrics})

    if not cases:
        raise ValueError("No backend-valid held-out records to evaluate")
    result = {
        "task": runtime.task_type, "backend": backend, "split": split,
        "checkpoint": checkpoint["checkpoint_path"], "revision_count": checkpoint["revision_count"],
        "heldout_count": len(heldout), "evaluated_count": len(cases), "excluded": excluded,
        "metrics_percent": {key: 100 * total / len(cases) for key, total in totals.items()},
        "cases": cases,
    }
    output_path = output_path or run_dir / "evaluation.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, result)
    return result
