![Mirages in the Machine. In rotated controls, retrieval precision starts at 26.4%, rises to 34.6% with a fresh search and falls to 15.7% when keeping the original feature.](docs/figures/overview.png)

# Mirages in the Machine

**How Centring Changes What a Vision Feature Retrieves**

Faraz Akhtar · Research manuscript

[**Read the full paper**](Mirages.pdf) · [10-page version](Mirages-Pages-1-10.pdf) · [Editable Word file](Mirages.docx) · [Results](analysis/summary.md) · [Reproduction guide](REPRODUCING.md)

Suppose you find a feature that picks out aeroplanes. You change how the model's inputs are centred, run the search again and get a better gallery. **What happened to the feature you found the first time?**

We tested this on 25,000 images with eight sparse autoencoders (SAEs) fitted to one OpenCLIP vision transformer. In every setting we tested with randomly rotated encoders, repeating the search improved average precision while keeping the original feature hurt it. The fitted encoders gave a more mixed answer.

## One change, two experiments

We split each dataset into two balanced halves. On the first half, we selected one feature per class. On the second, we ranked images by that feature's response and took the top 10%. Precision measures how many of those images belong to the target class. Tied images share the remaining slots equally, including ties at zero.

We moved the centre from the mean of the first half to the value stored in the SAE checkpoint. Then we compared two ways to evaluate the change.

| Mean test precision | Starting point | Search again | Keep the original feature |
|:---|---:|---:|---:|
| Rotated controls | 26.4% | **34.6%** | **15.7%** |
| Fitted encoders | 47.8% | **49.8%** | **46.0%** |

The controls rotate all feature directions together, preserving their lengths, pairwise angles and learned biases. A fresh search measures how well we can find a feature under each setting. Keeping the original feature tests whether that particular feature still works.

[Compare both searches](analysis/portability.csv) · [Inspect individual settings](analysis/portability_cells.csv) · [Read the scoring rules](contract.md)

## Why the same feature can retrieve different images

Changing the centre adds a constant to each feature's raw score across images. The constant differs between features. That matters because the SAE keeps only the highest-scoring features **within each image**.

![Illustrative one-slot gate. Feature A scores 7 and 5, while B scores 8 and 4. Adding two to A on both images lets A win image 1 as well as image 2.](docs/figures/gate.png)

In this toy example, A ranks image 1 above image 2 both times. Initially, it survives the competition only on image 2. After the shift it survives on both. The real encoders keep the top 64 of 49,152 features per image.

## Where the pattern holds

We tested CIFAR-10, EuroSAT and STL-10 at four transformer blocks, using the whole-image summary token (CLS) and a single central patch. That gives 24 settings. Each control point averages ten classes and 19 rotations.

![Precision change by dataset, token and block. The two comparisons go in opposite directions in every rotated setting. Fitted encoders show mixed effects, including large losses for EuroSAT CLS.](docs/figures/freeze.png)

*Each vertical line connects two changes from the same starting score. The rows use different scales. Values are percentage points.*

- **Rotated controls.** All 24 setting averages rose with a fresh search and fell with the original feature.
- **Fitted encoders.** That pattern held in 3 of 24 settings. Keeping the feature improved precision in 15 settings, but losses on EuroSAT pulled the overall average down.
- **When features went silent.** In 12 of 240 fitted selections, the original feature stopped firing on every test image. The other 228 averaged 47.8% precision before the move and 47.9% afterwards.

[Figure 1 in the paper](paper/figures/freeze.pdf) · [Firing diagnostics](analysis/silence.csv) · [Complete numerical summary](analysis/summary.md)

## What accounts for the change?

We followed both winning features across both centres. For each feature we also counted how many images activated it, then took that many images in the order of its raw scores. This reference lets us separate three contributions to the score change.

| Contribution | Question |
|:---|:---|
| Winner replacement | What changes when we switch from the old winner to the new one? |
| Firing rate | How much does the reference score change when the same feature fires more or less often? |
| Residual | How does the gap between the actual and reference selections change? |

![Rotated controls by dataset and token. Replacement and firing rate make positive average contributions in each group. The residual varies in sign.](docs/figures/parts.png)

*The three signed contributions add to the total. This figure uses the paper's chance-adjusted score J multiplied by 100. Precision in percent equals 10 + 90 × J.*

The terms can cancel. They describe the measured difference and do not establish its causes. [Worked example](paper/figures/example.pdf) · [Method](decomposition.md) · [Data](analysis/decomposition.csv)

### Can one feature serve both centres?

Choosing a feature by its weaker score at the two centres raised average precision at the weaker endpoint in rotated controls from **14.7% to 20.3%** compared with choosing at the checkpoint centre alone. At a midpoint we never used to select features, precision fell from **29.6% to 27.4%**. The choice depends on what you want to protect.

[Compare all four selection rules](analysis/transfer.csv) · [Midpoint experiment](transfer.md)

## Reproduce the results

The quick check uses the saved results. After installing dependencies, you can run it offline on a CPU without model weights, API keys or a Kaggle account.

```bash
git clone https://github.com/Faraz-NIT/MirageAIinterpretability.git
cd MirageAIinterpretability
sha256sum --quiet -c SHA256SUMS
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash replay.sh check
```

| Goal | Command |
|:---|:---|
| Test the scoring rules on synthetic examples | `bash replay.sh test` |
| Recompute summary tables and paper figures | `bash replay.sh figures` |
| Rebuild the PDF with LaTeX and BibTeX | `bash replay.sh paper` |
| Refresh the README graphics with Poppler installed | `python docs/render_overview.py` |

Run the checksum check before regenerating files. For the six GPU jobs, CPU comparison, additional packages and limits of each check, see the [full reproduction guide](REPRODUCING.md) and [Kaggle instructions](kaggle/README.md).

## Repository guide

| Start here | What you'll find |
|:---|:---|
| [Study plan](plan.md) · [Data](docs/newdata.md) · [Models](MODEL_NOTES.md) | Sampling, checkpoint selection and controls |
| [Main experiment](run_panel.py) · [Scoring](score_revision.py) | Feature selection and held-out retrieval |
| [Crossed evaluation](run_contrast.py) · [Transfer](run_transfer.py) | Tracking winners and testing the midpoint |
| [Results](results/) · [Analysis](analysis/) | Per-class scores, retained arrays, run records and aggregate estimates |
| [Paper](paper/) · [Word export](word/) | LaTeX, references, figures and editable document export |
| [Verification](docs/validation.md) · [Research workflow](docs/workflow.md) | Replays, assumptions and checks still requiring human review |

## Scope and limitations

The primary comparison repeats the search at each centre. Following the original winner and testing a midpoint were exploratory analyses on the same images. The 24 settings share images or fitted models. Reported Monte Carlo errors quantify variation across rotations with those inputs fixed.

These experiments measure class retrieval. They cannot establish how a person would interpret a feature or whether the vision model uses it to make a decision. Full searches can be reconstructed from retained arrays for CIFAR-10 block 5. Other settings have score records and consistency checks.

Sakana AI's [AI Scientist v3](https://github.com/SakanaAI/AI-Scientist-v3) and Codex assisted with design, implementation, analysis and writing. Verification was automated. The manuscript has not received independent human verification.
