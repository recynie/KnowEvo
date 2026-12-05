import json
from unittest.mock import patch

import numpy as np
import pytest
from scipy.stats import beta

from KnowEvo.ace.ace import ContextBlock
from KnowEvo.pl.code_block_trainer import Trainer
from KnowEvo.pl.config import Config


@pytest.mark.parametrize("method", ["posterior_lcb", "condition_lcb"])
def test_training_draws_from_eligible_success_posteriors(method):
    family = ContextBlock("root", selection_method=method)
    for index in range(100):
        family.add_op([{"op": "ADD", "addition": str(index)}], parent_nid="0")
    family.data("0").runs_history.update(total=48, success=26, condition_true_positive=26)

    with patch.object(np.random, "beta", side_effect=[0.25, 0.75]) as draw:
        selected, trace = family.sample_with_trace(temperature=0.5, allowed_node_ids={"0", "100"})

    assert [call.args for call in draw.call_args_list] == [(27, 23), (1, 1)]
    assert selected in {"0", "100"}
    assert trace["ineligible_candidates_count"] == 99
    probabilities = {item["node_id"]: item["prob"] for item in trace["candidates"]}
    assert probabilities["100"] == pytest.approx(np.e / (1 + np.e))


def test_node_bounds_with_and_without_observations():
    bounds = {"posterior_lcb": beta.ppf(0.05, 27, 23), "condition_lcb": 0.5755373369}
    for method, observed_bound in bounds.items():
        node = ContextBlock("root", selection_method=method).data("0")
        assert node.lcb_score == pytest.approx(0.05)
        node.runs_history.update(total=48, success=26, condition_true_positive=26, condition_false_positive=22)
        assert node.lcb_score == pytest.approx(observed_bound)


@pytest.mark.parametrize(("method", "expected_node"), [("posterior_lcb", "1"), ("condition_lcb", "0")])
def test_configured_checkpoint_selection(tmp_path, monkeypatch, method, expected_node):
    monkeypatch.setitem(Config.config, "selection", {"method": method})
    monkeypatch.setattr("KnowEvo.pl.code_block_trainer.validate_block_trajectory_contract", lambda block: {"ok": True})
    source = """
class EmptyBlock:
    mechanism = "test"

    def condition(self, inputs):
        return False

    def action(self, inputs):
        return []
"""
    trainer = Trainer(run_dir=tmp_path, seed_block_sources=[source])
    family = trainer.block_trees[0]
    family.data("0").runs_history.update(total=20, success=18, condition_true_positive=18, condition_false_positive=2)
    family.add_op(
        [{"op": "ADD", "addition": "\n"}],
        parent_nid="0",
        runs_history={
            "total": 20,
            "success": 19,
            "condition_true_positive": 1,
            "condition_false_negative": 18,
            "condition_true_negative": 1,
        },
    )
    trainer._save_best_candidate_checkpoint(revision_count=1, reason="training_complete")
    saved = json.loads((tmp_path / "best_candidate.json").read_text())
    assert saved["selection"] == {"0": expected_node}
    assert saved["selection_method"] == method
    assert (tmp_path / saved["checkpoint_path"]).is_file()
