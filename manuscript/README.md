# Quality-Sensitive Stopping in Perceptual Organization

Updated 2026-12-17. This package accompanies the five main figures for Experiments 1–6.

| Figure | Content | Source |
|---|---|---|
| [1](figures/Figure1.png) · [PDF](figures/Figure1.pdf) · [SVG](figures/Figure1.svg) | Task and conceptual illustration | [Python](scripts/figure1.py) |
| [2](figures/Figure2.png) · [PDF](figures/Figure2.pdf) · [SVG](figures/Figure2.svg) | Reliability and scaling | [Python](scripts/figure2.py) |
| [3](figures/Figure3.png) · [PDF](figures/Figure3.pdf) · [SVG](figures/Figure3.svg) | Endpoint, search and stopping benchmarks | [Python](scripts/figure3.py) |
| [4](figures/Figure4.png) · [PDF](figures/Figure4.pdf) · [SVG](figures/Figure4.svg) | Anchor-RNN stopping and action predictions | [Python](scripts/figure4.py) |
| [5](figures/Figure5.png) · [PDF](figures/Figure5.pdf) · [SVG](figures/Figure5.svg) | Acceptance and continuation judgments | [Python](scripts/figure5.py) |

## Rebuild figures with separate plotting inputs

The exported artwork and source code are included. Figure 1 runs without study data. For Figures 2–5, first supply the tables described in [INPUTS.md](INPUTS.md) in a local `data/` folder. These tables are excluded from the public release.

From this directory with Python 3.10 or later, run

```sh
python -m pip install -r requirements.txt
python build.py
```

The scripts read the separately supplied plotting tables and write to `rebuilt/`. The archived exports in `figures/` stay unchanged. The reference rendering uses Arial. Missing fonts and differences between graphics libraries may affect layout.

## Plotting tables

- Figure 1 is schematic. The point layout is also used for Figure 5a,b.
- Figure 2 uses group counts, paired agreement, test–retest counts and condition contrasts. The approximately equal-size random partition is a descriptive reference. The matched within–between comparison uses the same observers.
- Figure 3 uses base-array means for the human and benchmark partitions, aperture search actions and held-out stopping losses. The two tests in panel c compare models against the process-only baseline.
- Figure 4 uses held-out estimates, paired tests, individual plotted values, participant-level log losses and candidate probe statistics. Panels c and d use at least two anchors. Panel f uses nonterminal states with at least one anchor. The alternative rule in c adds current silhouette and its change. Missing values use the training mean after undefined changes are set to zero. The aperture AUC in c uses the unchanged full-view readout.
- Figure 5 uses study-local numeric codes. The displayed-quality analysis includes 72 observers with verified records, 64 candidate displays and 49 arrays. In acceptance.csv, q is displayed silhouette standardized within effective group count and point count. The adjustment variables are standardized. In continuation.csv, y indicates a judgment that continuing was necessary. The table includes 8,000 second-stage judgments from 80 observers across 54 starting states, 50 per observer.

## Additional analysis and training code

The plot rebuild is independent of model training. The corrected add/delete [Anchor-RNN](model/README.md) includes training, transfer, evaluation, probe and rollout code. Full retraining requires a separate sequence file. No raw browser logs, participant filenames, private training sequences, checkpoints or manuscript drafts are distributed here.

From the GitHub checkout, run the following commands inside `manuscript/` to use the de-identified anchor states in the parent repository.

```sh
python analysis/clustered_hazard.py
python analysis/competitive_stopping_models.py
```

The clustered fit omits the redundant revision count because event index equals anchor count plus twice the revision count. The competitive specifications follow the original analysis. Its K-dependent specification duplicates the anchor-count predictor.

After a complete 25-cell training run with the matching source trial order and model dependencies, run `analysis/compare.py`, `analysis/actions.py`, `analysis/check.py` and `analysis/paired.py` in that order from this directory. These write intermediate results in `rebuilt/`. The plot scripts use the local tables unless those inputs are explicitly replaced.

[File checksums](SHA256SUMS) cover this snapshot. See the parent repository for the research-use terms.
