# Mirages in the Machine

Changing the centre of a sparse autoencoder shifts each feature's raw response by the same amount on every image. Its ranking before the gate stays fixed. Why can its ranking after the gate change so much?

Start with the [research draft](paper/paper.pdf) and [measured results](analysis/summary.md). The main comparison uses **25,000 images, eight Prisma sparse autoencoders on one OpenCLIP backbone and 19 rotations per setting**. The eight checkpoints combine four blocks with two kinds of input, the CLS token and a single central patch. Within each of the 24 dataset–checkpoint settings, the two centres share the same rotations.

With the retrieval budget held at one tenth of the split, moving from the discovery mean to the checkpoint centre lifted mean held-out precision for the rotated banks from **26.4% to 34.6%**. The increase was positive in every setting after averaging over draws and labels. That comparison selects a fresh winner at each centre. In the exploratory crossed analysis, keeping the feature selected at the discovery mean led to **15.7% precision** after the same move. Its average score fell in every setting. These conditional results describe class retrieval. They do not measure semantic interpretability, causal importance, or human agreement.

A second exploratory analysis asked whether one feature could work at both centres. For each feature we took the lower of its two discovery scores and chose the feature for which that score was highest. On rotated banks, the lower test precision across the two centres averaged **20.3%**, compared with **14.7%** when choosing at the checkpoint centre alone. At the unsearched midpoint that same rule scored **27.4%** versus **29.6%**. The stricter rule traded midpoint accuracy for endpoint consistency. See [the full transfer results](analysis/transfer.csv) for all four selection rules and both orientations.

## Check the archive offline

Start at the repository root on Linux with Python 3.12. To check the release hashes, run the first line before rebuilding any outputs. Installation needs access to a package index. The subsequent replay commands require no accounts, model downloads, GPU or LLM calls.

```bash
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash replay.sh check
```

Keep assertions on. Set the environment variable `PYTHON` to an absolute path if using a different interpreter. Each step runs in a fresh process. To preserve the distributed files, run the rebuilding commands on a separate copy.

| Command | What it does |
|---|---|
| `bash replay.sh check` | Check design files, job payloads, main, crossed and midpoint results, saved CPU comparison and the quick glyph audit. |
| `bash replay.sh test` | Exercise synthetic fixtures, including ties, sparse caps and deliberately corrupted records. PASS lines in this mode refer to fixtures. |
| `bash replay.sh full` | Run the synthetic tests and archive checks with all 1,995 Gaussian banks regenerated for the glyph appendix. |
| `bash replay.sh glyph` | Recompute the signed glyph analysis from saved arrays and replace the files under `results/newglyph/`. |
| `bash replay.sh figures` | Rebuild numerical summaries, figure PDFs and generated table content. |
| `bash replay.sh paper` | Rebuild summaries and figures, then compile the draft using PDFLaTeX and BibTeX. |

The paper build also needs a LaTeX installation with the standard math, graphics, font and bibliography packages plus `microtype`, `booktabs`, `hyperref` and `xurl`. Source text and manually typeset values describe the archived runs. Review them before interpreting results from a new machine. Rebuilding the document alone cannot refresh the prose. The quick audit replays all 50 fitted or initialized glyph banks and the first and last Gaussian bank in each stream, then checks every supplied score row and threshold. The full audit is slower.

## What was measured

| Stage | Design | Implementation | Evidence |
|---|---|---|---|
| Main comparison | [Internal plan](plan.md), [score contract](contract.md) | [Panel runner](run_panel.py), [scorer](score_revision.py) | `results/revcls/`, `results/revpatch/` |
| Exploratory decomposition | [Two winners, two centres](decomposition.md) | [Crossed runner](run_contrast.py), [count-matched reference](contrast.py) | `results/switchcls/`, `results/switchpatch/` |
| Exploratory transfer | [Two search centres and a midpoint](transfer.md) | [Selection and test](run_transfer.py) | `results/movecls/`, `results/movepatch/` |
| Supplementary supervised glyphs | [Signed response contrast](docs/newglyph.md) | [Reanalysis](newglyph.py) | `results/world/`, `results/audit/`, `results/newglyph/` |

The main plan followed earlier pilot results. [FROZEN.sha256](FROZEN.sha256) identifies the design and loader files. It supplies no external registration or independent timestamp. The decomposition was added after the main jobs launched. The transfer design followed inspection of the main results. The midpoint was excluded from search. It uses the same labelled images and lies between the two search centres. It tests interpolation within a fixed bank. The glyph appendix revisits a previously studied synthetic task.

For the sampling rules and pinned inputs see [dataset notes](docs/newdata.md), [model notes](MODEL_NOTES.md) and [checkpoint hashes](manifest.json). All source photos come from training partitions subdivided here into two equally sized sets. The first selects a feature per class. The second assesses that frozen choice. Fixed coverage ranks within a test batch with ties shared fractionally. It uses the known class size as a budget. A dense unit can still win by ranking the right images first. The separate strict sparse score gives zero to a winner over the test cap. No replacement is chosen.

To read the follow-ups, convert a fixed-coverage score J to retrieval precision with 0.1 + 0.9 J.

* In [portability.csv](analysis/portability.csv), the first letter denotes the search centre and the second denotes the test centre. The two-letter codes use `d` for the discovery mean and `c` for the checkpoint. For instance, `dc` follows the discovery-mean winner to the checkpoint centre.
* [Silence](analysis/silence.csv) gives descriptive subgroups defined by the winning feature's test activations. [Slot movement](analysis/slot_movement.csv) averages the fraction of the retrieval budget reassigned relative to the reference, counting both winners at both centres.
* In [transfer.csv](analysis/transfer.csv), `A` denotes the discovery mean, `B` the checkpoint centre and `C` the midpoint. The `lower` metric gives the average of the smaller endpoint score for each target.

[Scorer fields](docs/score_revision.md) describe the per-target CSVs. [Summary conventions](SUMMARY.md) explain paired effects, Monte Carlo standard errors and aggregate tables. The analysis gives every class, then every setting, equal weight. Uncertainty over random rotations holds models, datasets and splits fixed. Additional rotations do not add independent images or trained models.

## How far verification goes

* `kaggle/check_jobs.py` rebuilds and compiles each standalone script in temporary storage. It compares payload hashes and commands against `results/*_record.json`. These self-reported records support consistency checks. They do not authenticate a remote execution.
* `verify_revision.py` audits 56,160 target scores in 1,872 bank evaluations. It repeats full feature searches on 12 retained sparse arrays from block 5 of CIFAR-10. See [validation details](docs/validation.md) for what can be reconstructed from counts elsewhere.
* `verify_contrast.py` checks 9,600 signed decompositions, 38,400 underlying rows, endpoint choices, split identity and hashed arrays across repeated jobs. Marginal counts permit checks on the total variation bound. They cannot recover the intersection of two sets.
* `verify_estimates.py` separately recomputes 2,308 main, decomposition and cross-centre estimates plus 448 transfer estimates. It checks signs and rotation errors where supplied.
* `verify_transfer.py` checks the four discovery rules across 4,800 paired class searches, including all 19,200 selected rows. It compares both endpoint scores against the crossed jobs and each endpoint winner against the main job. For CIFAR-10 block 5, both token types and draws −1 and 0, it replays 160 rule-specific selections from all 49,152 columns with exact integer comparisons, then reconstructs their held-out scores at all three centres. Elsewhere it checks consistency and optimality among reported choices only. It cannot certify unrecorded candidates or reconstruct midpoint scores from raw images.
* `check_cpu.py --verbose` compares the supplied CPU trace with the native-orientation GPU rows from CIFAR-10 block 5 CLS. Both centres, all ten classes and three metrics give 60 endpoints. The CPU path uses a separate six-block implementation with shared preprocessing and scorer. This is a limited cross-backend check.
* `verify_glyph.py --full` performs an independent numerical replay from saved representations and sparse codes. [Glyph audit details](docs/glyph_audit.md) document what was rerun.

The work used Sakana AI's AI Scientist and Codex for research, implementation and writing. Numerical checks were automated. There was no human-subjects study or independent human verification. No journal decision is implied.

## Recompute from the source assets

Use a fresh destination. The public datasets, third-party weights, complete activation matrices, private logs, credentials and agent sessions are excluded. Check each provider's terms. The loaders download pinned public files and verify their hashes. Image decoding, floating-point kernels and ordering near tied cutoffs may vary across platforms.

### CPU trace

The measured host used Python 3.12 on Linux. For CPU inference and glyph refitting install the additional packages listed in [cpu-lock.txt](cpu-lock.txt). Use a separate environment from the Kaggle client.

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r cpu-lock.txt
python cpu_replay.py ../mirage-model-cache
python check_cpu.py --verbose
```

The inference script rewrites `results/cpu_replay.csv` in the working copy and downloads the required image partitions. The cache holds model weights. To request failure on differences above the numeric tolerance of 1e-12 use `python check_cpu.py --strict`. Start with the unmodified archive for the offline integrity check.

### Main and follow-up runs

Use [the private Kaggle helper](kaggle/README.md) in its own virtual environment. The six job names are `revcls`, `revpatch`, `switchcls`, `switchpatch`, `movecls` and `movepatch`. Build a reviewed script for each. This example creates only local files.

```bash
mkdir -p ../mirage-jobs
python kaggle/bundle.py revcls ../mirage-jobs/revcls.py
```

Each job requires Internet for the pinned datasets and models. Pass `--internet` to the helper's `push` command only after reviewing the script and available GPU quota. Keep authentication outside this directory. The supplied records identify the actual GPU and major runtime versions. Retrieve each completed job using its specific version. Extract the job ZIPs into a fresh shared directory such as `../mirage-rerun`, keeping each job's subdirectory and its adjacent JSON record. Keep the download logs private. Check the combined outputs with the following commands.

```bash
python kaggle/check_jobs.py --results ../mirage-rerun
python verify_revision.py --results ../mirage-rerun
python verify_contrast.py --results ../mirage-rerun
python verify_transfer.py --results ../mirage-rerun
python summarize.py --results ../mirage-rerun --out ../mirage-analysis
```

For local inference on a suitably provisioned machine, use the commands recorded in each job's JSON file with a different `--out` path. Install a PyTorch build for that device, NumPy, SciPy, Pillow, PyArrow and safetensors. The runners default to CUDA. Passing `--device cpu` trades GPU memory for considerably longer computation. Reserve several gigabytes for model files and working memory. Local execution bypasses the remote wrapper, so no remote job record is produced.

### Optional glyph retraining

The released appendix uses the five saved evaluation seeds, 2 through 6. The original classifier training job also included seeds 0 and 1 for earlier analyses. The archived [training record](results/world_record.json) gives the full source hash and command. The new signed analysis requires only the five evaluation seeds and the learned and untrained feature banks.

For the same representations with fresh CPU fits, copy the five supplied `results/world/world_*.npz` files to a fresh `../glyph-run/world/` and start at the audit step below. For new classifier training, first run the world step with CUDA-enabled PyTorch. A CPU variant is available with `--device cpu`. Run the remaining steps using the CPU environment.

```bash
python world.py --out ../glyph-run/world --device cuda --seeds 0 1 2 3 4 5 6 --epochs 70
python audit.py --world ../glyph-run/world --out ../glyph-run/audit --seeds 2 3 4 5 6 --methods learned untrained --device cpu --runs 5 --epochs 20
python newglyph.py --results ../glyph-run --out ../glyph-run/newglyph
python verify_glyph.py --archive ../glyph-run --results ../glyph-run/newglyph --full
```

The [world](docs/world.md) and [legacy fitting code](docs/audit.md) describe the classifier and sparse fits. The shortened audit command regenerates the needed code matrices. Its older pass tests can remain unavailable because their calibration controls are omitted. Only the sparse codes and representations enter the signed reanalysis. The old eligibility, share scores and calibration tables play no part in the revised glyph selection.

See [workflow and limitations](docs/workflow.md) for the automated research stages, timing of design decisions, and the available verification. The optional [Word export](word/README.md) is independent of the scientific checks.
