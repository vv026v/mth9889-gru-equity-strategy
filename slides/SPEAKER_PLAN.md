# Speaker plan for four presenters

The deck now has 24 main PDF pages (including the cover and four section dividers) and 11 backup pages. Hao’s results notes are untimed. The other speakers’ budgets remain unchanged.

Only the cover is unnumbered. Main numbering runs from 1/23 to 23/23; backup numbering runs from B1/11 to B11/11. Main slides show the presenter name at the bottom right, with a small gap above the page number. Backup slides show only the B-prefixed page number, with no presenter name. This table uses PDF page numbers.

| Presenter | Main slides | Printed footer numbers | Budget | Topic |
|---|---|---|---|---|
| Luwei Cai | 1, 2 | Cover, 1/23 | 1:05 | Opening and the short answer |
| Hongjun Ding | 3 to 8 | 2/23 to 7/23 | 4:00 | Setup, walk-forward test, ML ensemble, MLP and GRU |
| Hao Li | 9 to 14 | 8/23 to 13/23 | Untimed | Results, costs, performance against equal weight, non-ML benchmarks, significance |
| Luwei Cai | 15 to 17 | 14/23 to 16/23 | 3:00 | Additional experiments: history, allocation, comparison with equal weight |
| Yueqi Lin | 18 to 24 | 17/23 to 23/23 | 5:05 | Ablations, diagnostics of the original signals, the autoencoder risk model and its results, and the conclusions |

Order of speakers: Luwei (1-2) -> Hongjun (3-8) -> Hao (9-14) -> Luwei (15-17) -> Yueqi (18-24).

Handoff lines (last sentence of each block, then "Thanks, ..." from the next speaker):
- Slide 2, Luwei: "Hongjun will now take you through the setup, the models and how we made the comparison fair."
- Slide 8, Hongjun: "Did that extra history help after trading costs? Hao, over to you."
- Slide 14, Hao: "Luwei will now show what changes when we vary training history and portfolio construction."
- Slide 17, Luwei: "Yueqi will now show the original GRU ablations and risk-model experiments."

## Notes
- The additional-experiment block is provisionally assigned to Luwei, bringing Luwei's total to 4:05. Original sections retain their presenters.
- PDF 23 is a Conclusions divider between the risk-model results and the final conclusions (PDF 24).
- Additional-experiment sources and interpretation limits are in ADDITIONAL_EXPERIMENTS.md.
- Each slide's script note starts with `[Name]`; swapping a presenter is a quick edit in `body.tex`, `setup_models.tex` for Hongjun or `additional_experiments.tex` for Luwei.

## Rehearsal checklist
- Each presenter reads only their `[Name]` notes in `script.pdf`; each page shows the slide beside the script.
- Backup slides (PDF pages 25 to 35, numbered B1/11 to B11/11) are for questions. Suggested owners: Hongjun for the sign-flip, slow-feature and robustness slides;
  Yueqi for the risk-model, ablation and Sharpe-vs-random slides; Hao for equity curves and seeds/windows; Luwei for the GRU diagram and limitations.
- Rehearse the handoff from the significance results to the additional experiments.
