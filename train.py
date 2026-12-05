from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from KnowEvo.env import load_KnowEvo_dotenv


def _load_entrypoint_dotenv() -> None:
    load_KnowEvo_dotenv(override=True)


_load_entrypoint_dotenv()

from KnowEvo.pl.code_block_trainer import Trainer
from KnowEvo.pl.config import Config
from torch.utils.data import Subset

from KnowEvo.pl.dataset import BrendaPromptDataset, make_dataloaders, split_indices
from KnowEvo.pl.evaluation import evaluate_checkpoint, write_json
from KnowEvo.toml_compat import load as load_toml
from KnowEvo.pl.log import setup_logging
from KnowEvo.pl.reward import (
    RewardBackendUnavailableError,
    ResolvedTaskRuntime,
    apply_resolved_task_backend_selection,
    resolve_configured_task_runtime,
)

try:
    import coredumpy
except ImportError:
    coredumpy = None

logger = logging.getLogger(__name__)

TASK_TYPE_TO_REWARD_BACKEND = {
    "stability": "rosetta",
    "solubility": "saprot",
}

REWARD_BACKEND_ALIASES = {
    **TASK_TYPE_TO_REWARD_BACKEND,
    **{backend: backend for backend in TASK_TYPE_TO_REWARD_BACKEND.values()},
}


@dataclass(frozen=True)
class TrainRunProfile:
    name: str  # Profile label shown in logs and CLI output.
    num_epochs: int  # Total training epochs for this run.
    epoch_sample_size: int  # Forward cases sampled per epoch after warmup.
    warmup_start_forward_cases: int  # Initial forward-case budget at warmup start.
    warmup_epochs: int  # Number of warmup epochs before steady-state sampling.
    max_forward_cases: int  # Upper bound on accepted forward evaluations.
    revision_batch_size: int  # Minimum new accepted-feedback count that triggers a revision for one node.
    max_inflight_case_executions: int  # Concurrent accepted-case executions.
    max_revision_workers: int  # Concurrent revision workers.
    max_pending_revision_jobs: int  # Queue cap for pending revision jobs.
    node_sampling_backlog_threshold: int  # Per-node backlog threshold that makes a node sampling-ineligible (not a global queue limit).


def _default_profile() -> TrainRunProfile:
    return TrainRunProfile(
        name="default",
        num_epochs=100,
        epoch_sample_size=50,
        warmup_start_forward_cases=50,
        warmup_epochs=1,
        max_forward_cases=5000,
        revision_batch_size=10,
        max_inflight_case_executions=8,
        max_revision_workers=8,
        max_pending_revision_jobs=8,
        node_sampling_backlog_threshold=1,
    )


def _acceptance_profile() -> TrainRunProfile:
    return TrainRunProfile(
        name="acceptance",
        num_epochs=1,
        epoch_sample_size=2,
        warmup_start_forward_cases=1,
        warmup_epochs=1,
        max_forward_cases=2,
        revision_batch_size=2,
        max_inflight_case_executions=2,
        max_revision_workers=1,
        max_pending_revision_jobs=1,
        node_sampling_backlog_threshold=1,
    )


def _resolve_profile(profile_name: str) -> TrainRunProfile:
    normalized = str(profile_name or "default").strip().lower()
    if normalized == "acceptance":
        return _acceptance_profile()
    if normalized == "default":
        return _default_profile()
    raise ValueError(f"Unsupported train profile: {profile_name!r}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run KnowEvo code-block trainer.")
    parser.add_argument(
        "--profile",
        choices=["default", "acceptance"],
        default="default",
        help="Execution profile. 'acceptance' runs a bounded mini full-flow pass.",
    )
    parser.add_argument(
        "--max-forward-cases",
        type=int,
        default=None,
        help="Optional override for max forward cases.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Use a custom dataset JSON in place of the bundled data/proteins.json.",
    )
    parser.add_argument(
        "--dataset-size",
        type=int,
        default=None,
        help="Number of training samples to use from the dataset.",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Auto-map task_type to reward_backend at startup before runtime resolution.",
    )
    parser.add_argument("--experiment-split", help="Train and evaluate using a named split from the TOML file.")
    parser.add_argument("--split-config", type=Path, default=SPLIT_CONFIG, help="TOML file containing named data splits.")
    parser.add_argument(
        "--eval-every-revisions", type=int, default=0, metavar="N",
        help="Evaluate every N completed revision jobs during training (0 disables periodic evaluation).",
    )
    parser.add_argument("--evaluate-run", type=Path, help="Evaluate a saved run without training again.")
    return parser


def _normalize_selector(value: object) -> str | None:
    normalized = str(value or "").strip().lower()
    return normalized or None


def _canonicalize_reward_backend_selector(value: object) -> str | None:
    normalized = _normalize_selector(value)
    if normalized is None:
        return None
    return REWARD_BACKEND_ALIASES.get(normalized, normalized)


def _apply_auto_task_backend_mapping() -> tuple[str, str] | None:
    reward_config = dict(Config.get("reward", {}) or {})
    task_type = _normalize_selector(os.getenv("TASK_TYPE")) or _normalize_selector(
        reward_config.get("task_type")
    )
    if task_type is None:
        logger.info(
            "Auto-mapping skipped: no task_type selector found in TASK_TYPE or reward.task_type"
        )
        return None

    mapped_backend = TASK_TYPE_TO_REWARD_BACKEND.get(task_type)
    if mapped_backend is None:
        raise ValueError(
            f"Unsupported task_type for --auto: {task_type!r}. "
            f"Supported selectors: {sorted(TASK_TYPE_TO_REWARD_BACKEND)}"
        )

    configured_backend = _canonicalize_reward_backend_selector(os.getenv("REWARD_BACKEND")) or (
        _canonicalize_reward_backend_selector(reward_config.get("reward_backend"))
    )
    updated_reward_config = dict(reward_config)
    updated_reward_config["task_type"] = task_type
    updated_reward_config["reward_backend"] = mapped_backend
    updated_reward_config["reward_backend_default"] = mapped_backend
    Config.set_config(reward=updated_reward_config)
    os.environ["TASK_TYPE"] = task_type
    os.environ["REWARD_BACKEND"] = mapped_backend

    if configured_backend is not None and configured_backend != mapped_backend:
        logger.info(
            "Auto-mapped task_type=%s -> reward_backend=%s (overrode reward_backend=%s)",
            task_type,
            mapped_backend,
            configured_backend,
        )
    else:
        logger.info(
            "Auto-mapped task_type=%s -> reward_backend=%s",
            task_type,
            mapped_backend,
        )
    return task_type, mapped_backend


def _build_run_dir() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return Path(f"./runs/{timestamp}")


def _configure_crash_dump(run_dir: Path) -> None:
    if coredumpy is not None:
        coredumpy.patch_except(run_dir / "train.dump", exclude=[KeyboardInterrupt])
        return
    logging.getLogger(__name__).warning(
        "coredumpy is not installed; crash dumps are disabled for this run."
    )


def _build_trainer(profile: TrainRunProfile, run_dir: Path, **checkpoint_options) -> Trainer:
    return Trainer(
        revision_batch_size=profile.revision_batch_size,
        run_dir=run_dir,
        epoch_sample_size=profile.epoch_sample_size,
        max_forward_cases=profile.max_forward_cases,
        max_inflight_case_executions=profile.max_inflight_case_executions,
        max_revision_workers=profile.max_revision_workers,
        max_pending_revision_jobs=profile.max_pending_revision_jobs,
        node_sampling_backlog_threshold=profile.node_sampling_backlog_threshold,
        **checkpoint_options,
    )


def _build_reward_provider_resolution_config() -> dict[str, object]:
    saprot_config = dict(Config.get("saprot", {}) or {})
    return {
        "server_url": os.getenv("SERVER_URL"),
        "server_urls": os.getenv("SERVER_URLS"),
        "server_max_concurrency": os.getenv("SERVER_MAX_CONCURRENCY"),
        "server_initial_weights": os.getenv("SERVER_INITIAL_WEIGHTS"),
        "saprot_server_url": os.getenv("SAPROT_SERVER_URL")
        or saprot_config.get("server_url"),
        "saprot_timeout": saprot_config.get("timeout"),
    }


async def _resolve_training_reward_runtime() -> ResolvedTaskRuntime:
    reward_config = dict(Config.get("reward", {}) or {})
    return await resolve_configured_task_runtime(
        reward_config=reward_config,
        config=_build_reward_provider_resolution_config(),
        verify_backend_availability=True,
    )


def _apply_training_reward_runtime(resolved_runtime: ResolvedTaskRuntime) -> None:
    reward_config = dict(Config.get("reward", {}) or {})
    Config.set_config(
        reward=apply_resolved_task_backend_selection(
            task_type=resolved_runtime.task_type,
            reward_backend=resolved_runtime.reward_backend,
            reward_config=reward_config,
        )
    )


ROOT = Path(__file__).resolve().parent
SPLIT_CONFIG = ROOT / "KnowEvo/config/experiment_splits.toml"
BUNDLED_DATASET = ROOT / "data/proteins.json"
BUNDLED_SPLITS = ROOT / "KnowEvo/config/brenda_splits.json"


def _dataset_path(dataset_arg, *, previous_source=None):
    if previous_source == "bundled" and not dataset_arg:
        return BUNDLED_DATASET
    configured = dataset_arg or Config.get("reward", {}).get("dataset_path")
    if not configured and previous_source in {"custom", "legacy"}:
        raise ValueError("Pass the original training dataset with --dataset to evaluate this run.")
    return Path(configured or BUNDLED_DATASET).expanduser().resolve()


def _bundled_cohort(name):
    with BUNDLED_SPLITS.open(encoding="utf-8") as handle:
        return json.load(handle)[name]


def _training_dataset(dataset_arg, dataset_size):
    path = _dataset_path(dataset_arg)
    data = BrendaPromptDataset(path)
    if path == BUNDLED_DATASET and dataset_size is None:
        return data.subset_by_id(_bundled_cohort("knowevo_checkpoint_evaluation")["train"])
    count = 10000 if dataset_size is None else dataset_size
    if count <= 0:
        raise ValueError("--dataset-size must be positive")
    train_indices, _, _ = split_indices(len(data), min(count, len(data)))
    return Subset(data, train_indices)


def _experiment_datasets(run_dir, resolved_runtime, dataset, experiment_split, split_config, evaluate_only):
    manifest_path = run_dir / "experiment.json"
    saved = json.loads(manifest_path.read_text()) if evaluate_only and manifest_path.is_file() else None
    if saved and experiment_split and saved["name"] != experiment_split:
        raise ValueError("Requested split differs from the training run")
    if evaluate_only and not saved and not experiment_split:
        raise ValueError("Older checkpoints require an explicit --experiment-split")
    dataset_path = _dataset_path(dataset, previous_source=saved.get("dataset", "legacy") if saved else None)
    is_bundled = dataset_path == BUNDLED_DATASET
    if saved:
        manifest = saved
        manifest.pop("dataset_sha256", None)
        if (manifest["task"], manifest["backend"]) != (resolved_runtime.task_type, resolved_runtime.reward_backend):
            raise ValueError("Requested task/backend differs from the training run")
    else:
        source = split_config or SPLIT_CONFIG
        with source.open("rb") as handle:
            profiles = load_toml(handle)
        if experiment_split not in profiles:
            raise ValueError(f"Unknown split {experiment_split!r}. Available: {', '.join(profiles)}")
        options = profiles[experiment_split].copy()
        bundled_split = options.pop("bundled_split", None)
        manifest = {
            "name": experiment_split,
            "dataset": "bundled" if is_bundled else "custom",
            "parameters": options,
            "task": resolved_runtime.task_type,
            "backend": resolved_runtime.reward_backend,
        }

        if is_bundled and bundled_split:
            manifest["bundled_split"] = bundled_split

    options = dict(manifest["parameters"])
    partition = options.pop("evaluation_split")
    if partition not in {"validation", "test"}:
        raise ValueError(f"Unsupported evaluation split: {partition}")
    if "bundled_split" in manifest:
        cohort = _bundled_cohort(manifest["bundled_split"])
        records = BrendaPromptDataset(dataset_path)
        trainset = records.subset_by_id(cohort["train"])
        heldout = records.subset_by_id(cohort["heldout"])
        manifest["parameters"]["n_train"] = len(trainset)
        manifest["parameters"]["n_val" if partition == "validation" else "n_test"] = len(heldout)
    else:
        _, (trainset, valset, testset) = make_dataloaders(dataset_path, **options)
        heldout = valset if partition == "validation" else testset
    if not heldout:
        raise ValueError(f"Empty {partition} partition")
    if not evaluate_only:
        write_json(manifest_path, manifest)
    return trainset, heldout, manifest


async def run_train(
    profile_name: str,
    max_forward_cases: int | None = None,
    dataset: str | None = None,
    dataset_size: int | None = None,
    auto_map_task_backend: bool = False,
    experiment_split: str | None = None,
    split_config: Path | None = None,
    evaluate_run: Path | None = None,
    eval_every_revisions: int = 0,
) -> Path:
    if eval_every_revisions < 0:
        raise ValueError("--eval-every-revisions must be zero or a positive integer")
    if eval_every_revisions and evaluate_run:
        raise ValueError("--eval-every-revisions applies to training runs only")
    if eval_every_revisions and not experiment_split:
        experiment_split = "knowevo_checkpoint_evaluation"
    profile = _resolve_profile(profile_name)
    if max_forward_cases is not None:
        if max_forward_cases <= 0:
            raise ValueError("--max-forward-cases must be a positive integer")
        profile = TrainRunProfile(
            **{
                **profile.__dict__,
                "max_forward_cases": int(max_forward_cases),
            }
        )

    if evaluate_run is not None and not (evaluate_run / "best_candidate.json").is_file():
        raise ValueError(f"Missing checkpoint in {evaluate_run}")
    if dataset_size is not None and (experiment_split or evaluate_run):
        raise ValueError("--dataset-size cannot override a fixed experiment split")
    run_dir = evaluate_run or _build_run_dir()
    log_name = "evaluate.log" if evaluate_run else "train.log"
    setup_logging(Path(__file__).resolve().parent / "KnowEvo/config/log.toml", log_file=run_dir / log_name)
    _configure_crash_dump(run_dir)
    if auto_map_task_backend:
        _apply_auto_task_backend_mapping()

    resolved_runtime = await _resolve_training_reward_runtime()
    logger.info(
        "Resolved reward runtime: task_type=%s reward_backend=%s capability=%s",
        resolved_runtime.task_type,
        resolved_runtime.reward_backend,
        resolved_runtime.backend_capability.name,
    )
    _apply_training_reward_runtime(resolved_runtime)

    manifest = None
    if experiment_split or evaluate_run:
        trainset, heldout, manifest = _experiment_datasets(
            run_dir, resolved_runtime, dataset, experiment_split, split_config, evaluate_run is not None,
        )
    else:
        trainset = _training_dataset(dataset, dataset_size)
    last_evaluated = None
    if evaluate_run is None:
        logger.info("Training dataset size: %d", len(trainset))
        checkpoint_options = {}
        if eval_every_revisions:
            manifest["eval_every_revisions"] = eval_every_revisions
            write_json(run_dir / "experiment.json", manifest)

            async def evaluate_revision(checkpoint):
                nonlocal last_evaluated
                output = run_dir / "evaluations" / f"{checkpoint.stem}.json"
                result = await evaluate_checkpoint(
                    run_dir, heldout, resolved_runtime, manifest, checkpoint_path=checkpoint, output_path=output,
                )
                last_evaluated = (checkpoint, output)
                print(f"{output} {json.dumps(result['metrics_percent'])}", flush=True)

            checkpoint_options = {
                "best_candidate_revision_interval": eval_every_revisions,
                "evaluate_revision_checkpoint": evaluate_revision,
            }
        trainer = _build_trainer(profile, run_dir, **checkpoint_options)
        await trainer.train(
            train_dataset=trainset,
            num_epoch=profile.num_epochs,
            epoch_sample_size=profile.epoch_sample_size,
            warmup_start_epoch_sample_size=profile.warmup_start_forward_cases,
            warmup_epochs=profile.warmup_epochs,
            max_forward_cases=profile.max_forward_cases,
        )
    if manifest is not None:
        result = None
        if last_evaluated is not None:
            checkpoint, output = last_evaluated
            previous = json.loads(checkpoint.read_text())
            final = json.loads((run_dir / "best_candidate.json").read_text())
            # Forward observations can still change the selection or scores after the last revision.
            fields = ("revision_count", "selection_method", "selected_block_nodes", "metrics_by_block", "accept_threshold")
            if all(previous[key] == final[key] for key in fields):
                result = json.loads(output.read_text())
                result["checkpoint"] = final["checkpoint_path"]
                write_json(run_dir / "evaluation.json", result)
        if result is None:
            result = await evaluate_checkpoint(run_dir, heldout, resolved_runtime, manifest)
        print(f"{run_dir}/evaluation.json {json.dumps(result['metrics_percent'])}")
    return run_dir


def main() -> None:
    args = _build_parser().parse_args()
    try:
        asyncio.run(
            run_train(
                args.profile,
                max_forward_cases=args.max_forward_cases,
                dataset=args.dataset,
                dataset_size=args.dataset_size,
                auto_map_task_backend=args.auto,
                experiment_split=args.experiment_split,
                split_config=args.split_config,
                evaluate_run=args.evaluate_run,
                eval_every_revisions=args.eval_every_revisions,
            )
        )
    except RewardBackendUnavailableError as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
