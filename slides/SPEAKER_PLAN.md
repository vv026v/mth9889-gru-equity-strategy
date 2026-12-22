# Speaker plan for four presenters

The 16 main slides total 12:50 of speech, 50 seconds over the 12-minute target before handoffs. The 11 backup slides are for questions. The table uses PDF page numbers
(the printed footer numbers are 2 lower, because the first two slides are unnumbered).

| Presenter | Main slides | Printed footer numbers | Budget | Topic |
|---|---|---|---|---|
| Luwei Cai | 1, 2 | -- | 1:05 | Opening and the short answer |
| Hongjun Ding | 3 to 8 | 1 to 6 | 4:00 | Setup, walk-forward test, ML ensemble, MLP and GRU |
| Hao Li | 9, 10, 11 | 7, 8, 9 | 2:40 | The results table, performance against equal weight, significance |
| Yueqi Lin | 12 to 16 | 10 to 14 | 5:05 | Ablations, why memory and nonlinearity did not help, the autoencoder risk model and its results, and the conclusions |

Order of speakers: Luwei (1-2) -> Hongjun (3-8) -> Hao (9-11) -> Yueqi (12-16).

Handoff lines (last sentence of each block, then "Thanks, ..." from the next speaker):
- Slide 2, Luwei: "Hongjun will now take you through the setup, the models and how we made the comparison fair."
- Slide 8, Hongjun: "Did that extra history help after trading costs? Hao, over to you."
- Slide 11, Hao: "Yueqi will now show what our own ablations and risk model added."

## Notes
- Yueqi's block is 5:05, while Luwei has 1:05. To rebalance without changing who presents what, move one of
  the middle slides: the diagnostics slide (13, 1:00, written by Hongjun) or the risk-model method slide (14, 0:50) would take
  Yueqi to about 4:00 and bring another speaker to about 3:30 or 2:00.
- Within Yueqi's block there are two in-speaker transitions: "So why did none of the variants help?" (end of slide 12) and
  "Now our second deep-learning component, the risk model." (end of slide 13).
- Each slide's script note starts with `[Name]`; swapping a presenter is a quick edit in `body.tex` or `setup_models.tex` for Hongjun.

## Rehearsal checklist
- Each presenter reads only their `[Name]` notes in `script.pdf`; each page shows the slide beside the script.
- Backup slides (17 to 27) are for questions. Suggested owners: Hongjun for the sign-flip, slow-feature and robustness slides;
  Yueqi for the risk-model, ablation and Sharpe-vs-random slides; Hao for equity curves and seeds/windows; Luwei for the GRU diagram.
- Time one full run, and cut slide 10 (relative performance) if you are over.
