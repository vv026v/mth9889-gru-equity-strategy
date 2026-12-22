# Speaker plan for four presenters

The deck now has 23 main PDF pages (including the cover and four section dividers) and 11 backup pages. The three additional-experiment slides add a proposed 3:00, taking the speech budget to 15:50 before handoffs. The original 12-minute target requires cuts or faster delivery; section dividers have no additional script except Hongjun's existing introduction.

Only the cover is unnumbered. Main numbering runs from 1/22 to 22/22; backup numbering runs from B1/11 to B11/11. Main slides show the presenter name at the bottom right, with a small gap above the page number. Backup slides show only the B-prefixed page number, with no presenter name. This table uses PDF page numbers.

| Presenter | Main slides | Printed footer numbers | Budget | Topic |
|---|---|---|---|---|
| Luwei Cai | 1, 2 | Cover, 1/22 | 1:05 | Opening and the short answer |
| Hongjun Ding | 3 to 8 | 2/22 to 7/22 | 4:00 | Setup, walk-forward test, ML ensemble, MLP and GRU |
| Hao Li | 9 to 13 | 8/22 to 12/22 | 2:40 | Results, costs and benchmarks, performance against equal weight, significance |
| Luwei Cai | 14 to 16 | 13/22 to 15/22 | 3:00 | Additional experiments: history, allocation, comparison with equal weight |
| Yueqi Lin | 17 to 23 | 16/22 to 22/22 | 5:05 | Ablations, diagnostics of the original signals, the autoencoder risk model and its results, and the conclusions |

Order of speakers: Luwei (1-2) -> Hongjun (3-8) -> Hao (9-13) -> Luwei (14-16) -> Yueqi (17-23).

Handoff lines (last sentence of each block, then "Thanks, ..." from the next speaker):
- Slide 2, Luwei: "Hongjun will now take you through the setup, the models and how we made the comparison fair."
- Slide 8, Hongjun: "Did that extra history help after trading costs? Hao, over to you."
- Slide 13, Hao: "Luwei will now show what changes when we vary training history and portfolio construction."
- Slide 16, Luwei: "Yueqi will now show the original GRU ablations and risk-model experiments."

## Notes
- The additional-experiment block is provisionally assigned to Luwei, bringing Luwei's total to 4:05. Original sections retain their presenters.
- PDF 22 is a Conclusions divider between the risk-model results and the final conclusions (PDF 23).
- Additional-experiment sources and interpretation limits are in ADDITIONAL_EXPERIMENTS.md.
- Each slide's script note starts with `[Name]`; swapping a presenter is a quick edit in `body.tex`, `setup_models.tex` for Hongjun or `additional_experiments.tex` for Luwei.

## Rehearsal checklist
- Each presenter reads only their `[Name]` notes in `script.pdf`; each page shows the slide beside the script.
- Backup slides (PDF pages 24 to 34, numbered B1/11 to B11/11) are for questions. Suggested owners: Hongjun for the sign-flip, slow-feature and robustness slides;
  Yueqi for the risk-model, ablation and Sharpe-vs-random slides; Hao for equity curves and seeds/windows; Luwei for the GRU diagram and limitations.
- Time one full run, and cut slide 12 (relative performance) if you are over.
