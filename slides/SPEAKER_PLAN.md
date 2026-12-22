# Speaker plan: 12 minutes, four presenters

13 main slides (about 11:25 of speech), then 11 backup slides for questions. Slide numbers below are the 13-slide count
(the printed footer numbers are 2 lower, because the first two slides are unnumbered).

| Presenter | Main slides | Printed footer numbers | Budget | Topic |
|---|---|---|---|---|
| Luwei Cai | 1, 2 | -- | 1:05 | Opening and the short answer |
| Hongjun Ding | 3, 4, 5 | 1, 2, 3 | 2:35 | The setup, the three models, how we made the comparison fair |
| Hao Li | 6, 7, 8 | 4, 5, 6 | 2:40 | The results table, performance against equal weight, significance |
| Yueqi Lin | 9, 10, 11, 12, 13 | 7 to 11 | 5:05 | Ablations, why memory and nonlinearity did not help, the autoencoder risk model and its results, and the conclusions |

Order of speakers: Luwei (1-2) -> Hongjun (3-5) -> Hao (6-8) -> Yueqi (9-13).

Handoff lines (last sentence of each block, then "Thanks, ..." from the next speaker):
- Slide 2, Luwei: "Hongjun will now take you through the setup, the models and how we made the comparison fair."
- Slide 5, Hongjun: "Hao will now show you what we found."
- Slide 8, Hao: "Yueqi will now show what our own ablations and risk model added."

## Notes
- Yueqi's block is 5:05, almost half the talk, while Luwei has 1:05. To rebalance without changing who presents what, move one of
  the middle slides: the diagnostics slide (10, 1:00, written by Hongjun) or the risk-model method slide (11, 0:50) would take
  Yueqi to about 4:00 and bring another speaker to about 3:30 or 2:00.
- Within Yueqi's block there are two in-speaker transitions: "So why did none of the variants help?" (end of slide 9) and
  "Now our second deep-learning component, the risk model." (end of slide 10).
- Each slide's script note starts with `[Name]`; swapping a presenter is a quick edit in `body.tex`.

## Rehearsal checklist
- Each presenter reads only their `[Name]` notes in `script.pdf`; each page shows the slide beside the script.
- Backup slides (14 to 24) are for questions. Suggested owners: Hongjun for the sign-flip, slow-feature and robustness slides;
  Yueqi for the risk-model, ablation and Sharpe-vs-random slides; Hao for equity curves and seeds/windows; Luwei for the GRU diagram.
- Time one full run, and cut slide 7 (relative performance) if you are over.
