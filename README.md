# What can an activation patch tell us about a prompt?

Research code and measurements for *Sharp bounds on behavioral failure at reachable hidden states*. The archive contains the exact prompts, intact margins and activation transplants for two Qwen panels, the paired option-order experiment, and the seeded graph and ranking checks. Read the [experimental results](results/results.pdf) or the [illustrated manuscript](results/reachable-margins.pdf).

The clearest example is silver. The recipient favored 47 over 48 by 1.250 logits. Patching in the second phrasing's block-14 state increased that preference to 1.375, even though the intact second phrasing favored 48 by 0.500. Across the atomic panel, the transferred bound covered 22/22 withheld margins on the 11 questions satisfying it, and 1/2 on the remaining question. All 24 intervals included zero.

## Rebuild from the archived measurements

Use Python 3.11. The reference interpreter was CPython 3.11.5. From the repository root, create and activate a virtual environment, then run the following commands. On Windows PowerShell the activation command is `.venv\Scripts\Activate.ps1`. On Linux or macOS use `source .venv/bin/activate`.

```sh
python -m venv .venv
# Activate the environment before installing the dependencies.
python -m pip install -r requirements.txt
python reproduce.py analyze
```

The analysis runs on CPU. Once the pinned packages are installed, it requires no network or model weights. It verifies the three experimental archives and both diagnostic files, regenerates the CSV tables, runs the 10,000 subject bootstrap draws and the 780 graph LPs, draws both paper figures and the earlier cycle-floor figure, and typesets the three-page results PDF. Independent rational-arithmetic checks enumerate simple paths and verify all 24 primary intervals. The default destination is `results/`. Use `python reproduce.py analyze --out build/reanalysis` to keep the shipped outputs for comparison. Use standard Python execution with assertions enabled.

The paper source is [paper/reachable-margins.tex](paper/reachable-margins.tex). With Tectonic installed, the following commands rebuild both PDFs into the same output directory. Tectonic may download its TeX bundle on first use. The measured-results PDF itself only requires Python.

```sh
python reproduce.py analyze --out build/reanalysis
python reproduce.py paper --results build/reanalysis
```

## Repeat the transformer experiments

The measured runs used the Qwen2.5-1.5B **base** model at revision `8faed761d45a263340a0528343f099c05c9a4323`. The reference environment used Windows, an NVIDIA GeForce RTX 4050 Laptop GPU with 6 GiB of memory, driver 576.57, PyTorch 2.5.1+cu121 and Transformers 5.11.0. Matching the batch size, dtype and attention backend matters for these small logit differences.

In the activated environment, install the CUDA build from the PyTorch index, then install the pinned inference dependencies. The collection command obtains the exact tokenizer and model revision from Hugging Face, generates both panels, replays the 48 original atomic prompts and scores the swapped prompts. It then compares every stored measurement with the archive.

```sh
python -m pip install "torch==2.5.1+cu121" --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r environment/inference-windows-py311.txt
python reproduce.py collect --out rerun
python reproduce.py analyze --data rerun --out build/from-model
```

For an offline collection, add `--checkpoint PATH_TO_LOCAL_SNAPSHOT` to `collect`. The seven expected file digests, including those of the weights and tokenizer, are in [environment/checkpoint.sha256](environment/checkpoint.sha256). A user-supplied path must contain that snapshot. The release comparison checks exact values and reports the first differing field per file. It reports environment differences separately. Other accelerators or numerical settings can change values near ties. The paired order control requires CUDA with BF16 support.

To run the three acquisition stages individually, create an empty output directory first.

```sh
python experiments/qwen_pilot.py --panel initial --output rerun/pilot.json
python experiments/qwen_pilot.py --panel atomic --output rerun/atomic.json
python experiments/order.py --input rerun/atomic.json --output rerun/swapped.json
python reproduce.py compare rerun
```

## Experiment index

| Experiment or check | Implementation | Where to inspect the result |
|---|---|---|
| Intact forced choices, both intervention depths, gradient pairings and complete directed edits | `experiments/qwen_pilot.py`, `analyze.py` | `data/pilot.json`, `data/atomic.json`, `results/prompts.csv`, `patches.csv` |
| Finite silver inversion and cycle lower bounds | `experiments/transfer.py`, `analyze.py`, `extract.py` | `results/summary.json`, `graphs.csv`, `pilot-figure.svg` |
| Budget transfer, anchor compatibility, interval and design comparisons | `experiments/transfer.py`, `verify.py` | `results/intervals.csv`, `anchor-sets.csv`, `analysis.txt` |
| Geometry, margin, derivative and patch ranking | `experiments/ranking.py` | `results/summary.json`, field `ranking` |
| Paired option order | `docs/order_protocol.txt`, `experiments/order.py`, `order_summary.py` | `data/swapped.json`, `results/order-signs.csv` |
| Synthetic graph extrema and minimax diameter | `experiments/check_theory.py` | `results/summary.json`, field `theory_check` |
| Numerical precision and batch-size diagnostics | `experiments/precision_checks.py` | [Diagnostic record](docs/diagnostics.md) |

Read [measurement conventions](docs/methods.md) for a language-independent reimplementation and [release verification](docs/verification.md) for the scope of the replay. The illustrated manuscript contains the proofs and citations. The proposed larger multi-checkpoint and conformal study has no empirical results in this release.
