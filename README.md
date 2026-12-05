# KnowEvo

Code for the NeurIPS 2026 paper [KnowEvo: Knowledge Evolution for Protein Optimization](https://neurips.cc/virtual/2026/poster/154305).

KnowEvo represents protein optimization strategies as executable rules. It uses feedback from SaProt for solubility and Rosetta for stability to guide a code agent as it revises those rules.

## 1. Install

On Linux with Python 3.11, run these commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sudo apt-get install bubblewrap
```

For MiniMax or Anthropic, also install Claude Code.

```bash
curl -fsSL https://claude.ai/install.sh | bash -s 2.1.330
export PATH="$HOME/.local/bin:$PATH"
```

For the stability task, install PyRosetta in the same environment. [PyRosetta installation](https://www.pyrosetta.org/downloads)

```bash
python -m pip install pyrosetta --find-links https://west.rosettacommons.org/pyrosetta/quarterly/release
```

## 2. Choose a model

Set the API key for your revision model in the shell or in a `.env` file at the repository root.

```bash
export KNOWEVO_API_KEY="your-api-key"
```

Choose the provider and model in [config.toml](KnowEvo/config/config.toml), or pass them on the command line. The default is MiniMax with `MiniMax-M2.7`.

| Provider setting | Service | Provider key variable |
| --- | --- | --- |
| `openai` | OpenAI or a compatible Chat Completions endpoint with tool calling | `OPENAI_API_KEY` |
| `anthropic` | Anthropic or a compatible endpoint for Claude Code | `ANTHROPIC_API_KEY` |
| `minimax` | MiniMax via Claude Code | `MINIMAX_API_KEY` |

You can use your provider's key variable in place of `KNOWEVO_API_KEY`. For a gateway, supply its API base URL and the model ID it lists.

```bash
python run.py solubility --provider openai --model YOUR_MODEL_ID \
  --base-url https://your-provider.example/v1
```

Use `--api-key-env MY_PROVIDER_KEY` to read an existing key variable. For a gateway that expects the key in a header such as `api-key`, add `--api-key-header api-key`.

## 3. Run

Choose a task. Each command starts the local scoring service, trains KnowEvo on the bundled data and evaluates the final checkpoint.

```bash
python run.py solubility
python run.py stability
```

The release includes 20,608 of the 21,196 records in the experiment dataset. The default split uses 9,728 of the original training records and 193 of the original validation records. Use `--experiment-split paper` for the paper split (4,876 training and 190 test records). [Dataset sources and attribution](data/ATTRIBUTION.md)

To use your own records, pass `--dataset path/to/proteins.json`. The file maps protein IDs to records with a `sequence` field, for example `{"protein_001": {"sequence": "MAEVKQLAEAGVE"}}`. To choose the training and evaluation sizes for your data, add a named split to [experiment_splits.toml](KnowEvo/config/experiment_splits.toml) and pass `--experiment-split NAME`.

Add `--eval-every-revisions 5` to evaluate every five completed revision jobs. SaProt selects an available GPU automatically. For stability on a GPU, set `ESMFOLD_DEVICES=cuda:0`.

The run directory under `runs/` contains `best_candidate.py`, the selected strategies, and `evaluation.json`, the final pass@1, pass@3, pass@5, MRR, MAP and NDCG@5. Intermediate reports appear in `evaluations/`.

## Citation

```bibtex
@inproceedings{xing2026knowevo,
  title     = {{KnowEvo}: Knowledge Evolution for Protein Optimization},
  author    = {Xing, Zijie and Liu, Xingyue and Wang, Runze and Hu, Luoming and Shen, Yanming},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=EhDIRuO3zy}
}
```
