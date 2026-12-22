# Speaker plan for four presenters

The deck now has 22 main PDF pages (including the cover and four section dividers) and 11 backup pages. The three additional-experiment slides add a proposed 3:00, taking the speech budget to 15:50 before handoffs. The original 12-minute target requires cuts or faster delivery; section dividers have no additional script except Hongjun's existing introduction.

Only the cover is unnumbered. Main numbering runs from 1/21 to 21/21; backup numbering runs from B1/11 to B11/11. Main slides show the presenter name at the bottom right, with a small gap above the page number. Backup slides show only the B-prefixed page number, with no presenter name. This table uses PDF page numbers.

| Presenter | Main slides | Printed footer numbers | Budget | Topic |
|---|---|---|---|---|
| Luwei Cai | 1, 2 | Cover, 1/21 | 1:05 | Opening and the short answer |
| Hongjun Ding | 3 to 8 | 2/21 to 7/21 | 4:00 | Setup, walk-forward test, ML ensemble, MLP and GRU |
| Hao Li | 9 to 12 | 8/21 to 11/21 | 2:40 | The results table, performance against equal weight, significance |
| Luwei Cai | 13 to 15 | 12/21 to 14/21 | 3:00 | Additional experiments: history, allocation, comparison with equal weight |
| Yueqi Lin | 16 to 22 | 15/21 to 21/21 | 5:05 | Ablations, diagnostics of the original signals, the autoencoder risk model and its results, and the conclusions |

Order of speakers: Luwei (1-2) -> Hongjun (3-8) -> Hao (9-12) -> Luwei (13-15) -> Yueqi (16-22).

Handoff lines (last sentence of each block, then "Thanks, ..." from the next speaker):
- Slide 2, Luwei: "Hongjun will now take you through the setup, the models and how we made the comparison fair."
- Slide 8, Hongjun: "Did that extra history help after trading costs? Hao, over to you."
- Slide 12, Hao: "Luwei will now show what changes when we vary training history and portfolio construction."
- Slide 15, Luwei: "Yueqi will now show the original GRU ablations and risk-model experiments."

## Notes
- The additional-experiment block is provisionally assigned to Luwei, bringing Luwei's total to 4:05. Original sections retain their presenters.
- PDF 21 is a Conclusions divider between the risk-model results and the final conclusions (PDF 22).
- Additional-experiment sources and interpretation limits are in ADDITIONAL_EXPERIMENTS.md.
- Each slide's script note starts with `[Name]`; swapping a presenter is a quick edit in `body.tex`, `setup_models.tex` for Hongjun or `additional_experiments.tex` for Luwei.

## Rehearsal checklist
- Each presenter reads only their `[Name]` notes in `script.pdf`; each page shows the slide beside the script.
- Backup slides (PDF pages 23 to 33, numbered B1/11 to B11/11) are for questions. Suggested owners: Hongjun for the sign-flip, slow-feature and robustness slides;
  Yueqi for the risk-model, ablation and Sharpe-vs-random slides; Hao for equity curves and seeds/windows; Luwei for the GRU diagram and limitations.
- Time one full run, and cut slide 11 (relative performance) if you are over.
