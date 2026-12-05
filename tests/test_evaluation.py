import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

import train
from KnowEvo.pl import evaluation


def test_paper_ranking_metrics():
    scores = evaluation.ranking_metrics([False, True, False, True])
    assert scores == pytest.approx({
        "pass@1": 0, "pass@3": 1, "pass@5": 1,
        "MRR": 0.5, "MAP": 0.5,
        "NDCG@5": (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3)),
    })
    assert not any(evaluation.ranking_metrics([]).values())
    assert not any(evaluation.ranking_metrics([False] * 5 + [True]).values())


def test_frozen_split_round_trip(tmp_path):
    data = tmp_path / "dataset.json"
    data.write_text(json.dumps({str(i): {"sequence": "A"} for i in range(8)}))
    config = tmp_path / "split.toml"
    config.write_text('[example]\nn_train=4\nn_test=1\nn_val=3\nseed=42\nevaluation_split="validation"\n')
    runtime = SimpleNamespace(task_type="solubility", reward_backend="saprot")
    def datasets(name, evaluate):
        return train._experiment_datasets(tmp_path, runtime, data, name, config, evaluate)
    training, validation, manifest = datasets("example", False)
    assert training.indices == [3, 4, 6, 7]
    assert validation.indices == [5, 0, 1]
    assert datasets(None, True)[2] == manifest
    with pytest.raises(ValueError, match="split differs"):
        datasets("paper", True)
    (tmp_path / "experiment.json").write_text(json.dumps({**manifest, "dataset_sha256": "legacy"}))
    with data.open("a") as f:
        f.write("\n")
    assert datasets(None, True)[2] == manifest


def test_bundled_and_custom_data_use_their_own_cohorts(tmp_path, monkeypatch):
    data = {str(i): {"sequence": "A"} for i in range(6)}
    bundled = tmp_path / "proteins.json"
    bundled.write_text(json.dumps(data))
    custom = tmp_path / "mine.json"
    custom.write_text(json.dumps(data))
    cohorts = tmp_path / "cohorts.json"
    cohorts.write_text(json.dumps({"example": {"train": ["2", "0"], "heldout": ["5", "1"]}}))
    config = tmp_path / "splits.toml"
    config.write_text('[example]\nbundled_split="example"\nn_train=4\nn_val=2\nseed=42\nevaluation_split="validation"\n')
    monkeypatch.setattr(train, "BUNDLED_DATASET", bundled)
    monkeypatch.setattr(train, "BUNDLED_SPLITS", cohorts)
    monkeypatch.setitem(train.Config.config, "reward", {})
    runtime = SimpleNamespace(task_type="solubility", reward_backend="saprot")
    def datasets(path, evaluate=False):
        return train._experiment_datasets(tmp_path, runtime, path, "example", config, evaluate)
    training, heldout, manifest = datasets(None)
    assert training.indices == [2, 0]
    assert heldout.indices == [5, 1]
    assert manifest["parameters"]["n_train"] == 2
    assert datasets(None, evaluate=True)[1].indices == heldout.indices
    training, heldout, manifest = datasets(custom)
    assert manifest["dataset"] == "custom"
    assert "bundled_split" not in manifest
    assert sorted(training.indices + heldout.indices) == list(range(6))
    with pytest.raises(ValueError, match="--dataset"):
        datasets(None, evaluate=True)

    # A user-defined split can share the experiment name and use its own counts.
    config.write_text('[example]\nn_train=3\nn_val=1\nseed=42\nevaluation_split="validation"\n')
    training, heldout, manifest = datasets(None)
    assert manifest["dataset"] == "bundled" and "bundled_split" not in manifest
    assert (len(training), len(heldout)) == (3, 1)


def test_released_cohorts_reference_distinct_bundled_records():
    records = set(json.loads(train.BUNDLED_DATASET.read_bytes()))
    cohorts = json.loads(train.BUNDLED_SPLITS.read_bytes())
    with train.SPLIT_CONFIG.open("rb") as handle:
        configs = train.load_toml(handle)
    assert set(cohorts) == {config["bundled_split"] for config in configs.values() if "bundled_split" in config}
    for cohort in cohorts.values():
        training, heldout = cohort["train"], cohort["heldout"]
        assert training and heldout
        combined = set(training + heldout)
        assert len(combined) == len(training) + len(heldout)
        assert combined <= records


def test_failed_scores_keep_rank_and_invalid_parents_are_excluded(tmp_path, monkeypatch):
    (tmp_path / "best_candidate.json").write_text(json.dumps({"checkpoint_path": "final.py", "revision_count": 0}))
    inputs = [({"id": s}, s) for s in ("A", "C", "X")]
    def validate(seq, record):
        if seq == "X":
            raise ValueError("unsupported")
    runtime = SimpleNamespace(
        task_type="solubility", reward_backend="saprot",
        provider=SimpleNamespace(validate_input=validate, describe_backend_state=dict),
    )
    async def parent(*args):
        return {}
    monkeypatch.setattr(evaluation, "_parent_bundle", parent)
    programs = [(1 - i / 3, SimpleNamespace(block_id=i, block_nid="0"), Path(str(i))) for i in range(2)]
    monkeypatch.setattr(evaluation, "_checkpoint_programs", lambda *_: programs)

    async def forward(self, shared):
        if shared["seq"] == "C":
            return "task_not_improved"
        shared["applied_mutation_json"] = [True]
        return "error_calculation_failed" if shared["generator_program_path"] == "0" else "task_improved"

    monkeypatch.setattr(evaluation.SingleHopFlow, "run_async", forward)
    result = asyncio.run(evaluation.evaluate_checkpoint(tmp_path, inputs, runtime, {}))
    assert result["evaluated_count"] == 2
    assert result["excluded"] == [{"id": "X", "reason": "unsupported"}]
    assert result["metrics_percent"]["pass@1"] == 0
    assert result["metrics_percent"]["pass@3"] == 50
    assert result["metrics_percent"]["MRR"] == 25
    assert json.loads((tmp_path / "evaluation.json").read_text()) == result


def test_revision_interval_freezes_each_due_checkpoint(tmp_path, monkeypatch):
    from KnowEvo.pl.code_block_trainer import Trainer

    async def evaluate(path):
        snapshots.append(json.loads(path.read_text()))

    source = """
class Example:
    mechanism = "test"
    def condition(self, inputs):
        return False
    def action(self, inputs):
        return []
"""
    monkeypatch.setattr("KnowEvo.pl.code_block_trainer.validate_block_trajectory_contract", lambda _: {"ok": True})
    snapshots = []
    trainer = Trainer(
        run_dir=tmp_path, seed_block_sources=[source],
        best_candidate_revision_interval=2, evaluate_revision_checkpoint=evaluate,
    )
    for count in range(6):
        trainer.block_trees[0].data("0").runs_history.update(total=count)
        trainer.revision_jobs_completed = count
        trainer._maybe_save_periodic_best_candidate_checkpoint()
        trainer._maybe_save_periodic_best_candidate_checkpoint()
    asyncio.run(trainer._evaluate_pending_checkpoints())
    assert [snap["revision_count"] for snap in snapshots] == [2, 4]
    assert [snap["metrics_by_block"]["0"]["total"] for snap in snapshots] == [2, 4]


def test_negative_revision_interval_is_rejected_before_training():
    with pytest.raises(ValueError, match="zero or a positive integer"):
        asyncio.run(train.run_train("default", eval_every_revisions=-1))
