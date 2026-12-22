# Speaker plan: 12 minutes, four presenters

| Presenter | Main slides | Budget | Topic | Handoff line (end of block) |
|---|---|---|---|---|
| Luwei Cai | 1, 2 | 1:05 | Opening and the short answer | "Hongjun will now take you through the setup and the models." |
| Hongjun Ding | 3, 4, 5 | 2:35 | Question and held-fixed setup, the three models, two rounds of fixes | "Hao will take you through the results." |
| Hao Li | 6, 7, 8 | 2:40 | Results table, performance vs equal weight, significance | "Yueqi will now show what our own ablations and risk model added." |
| Yueqi Lin | 9, 10, 11, 12 | 4:20 | Ablations with null controls, autoencoder risk model and its results, then "What this project shows" and the close | (closes the talk) |

Budgets sum to 10:40 of speech; the remaining ~1:20 is for transitions and pauses, giving 12:00.

## Why this split
- Blocks follow the story: opening, then how the test was built, then what it found, then our own extensions.
- Hongjun built v2 (the setup and fixes); Yueqi built the ablations and risk-model extension. These are assumptions from the commit history, so swap names freely: each slide's script note starts with `[Name]`, and the handoff lines are the first or last sentence of the note.
- Yueqi presents the project's own contributions and then the "What this project shows" slide, so the conclusions come from the person who built the ablations and risk model.

## Rehearsal checklist
- Each presenter reads only their `[Name]` notes in `script.pdf`; the printed pages show the slide beside the script.
- Backup slides (13 to 20) are for questions. Natural owners: Hongjun for equity curves, GRU diagram, robustness and attribution; Yueqi for seeds/windows, risk-model and ablation tables; Luwei for limitations.
- Time the full run once; Yueqi's block (4:20) is now the longest and Luwei's (1:05) the shortest. To rebalance, move slide 3 (the setup) to Luwei, or slide 7 or 8 from Hao.
