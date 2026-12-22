# Speaker plan: 12 minutes, four presenters

13 main slides (about 11:40 of speech), then backup slides for questions. Four contiguous blocks, so every
handoff is a single clean transition.

| Presenter | Main slides | Budget | Topic | Handoff line (end of block) |
|---|---|---|---|---|
| Luwei Cai | 1, 2, 3, 4 | 2:50 | Opening, the short answer, the question and setup, the three models | "Hao will now show you what we found, starting with how we fixed the pipeline." |
| Hao Li | 5, 6, 7 | 2:40 | Two rounds of fixes, the results table, performance vs equal weight | "Hongjun will now ask whether any of this is statistically real, and why." |
| Hongjun Ding | 8, 9, 10 | 3:05 | Significance, our ablations and null controls, why memory and nonlinearity did not help | "Yueqi will now turn to our second deep-learning component, the risk model." |
| Yueqi Lin | 11, 12, 13 | 3:05 | Autoencoder risk model and its results, then "What this project shows" and the close | (closes the talk) |

Budgets sum to 11:40 of speech; the remaining ~20 seconds absorb transitions.

## Why this split
- It follows the story: what we asked and how the test was built (Luwei), what the pipeline fixes and results were (Hao),
  whether the result is real and why (Hongjun, who wrote the diagnostics), then our second extension and the conclusions (Yueqi).
- Yueqi closes the talk, as requested, after presenting the risk model it summarizes.
- Block times are within about 25 seconds of each other.
- Assumptions to revisit: who presents the ablations (slide 9, built by Yueqi) and the setup. Each slide's script note
  starts with `[Name]`, and handoff lines are the first or last sentence of the note, so swapping a presenter is a
  quick edit in `body.tex` (search `[Name]`). Moving slide 9 to Yueqi would give her 4:20 and Hongjun 1:50.

## Rehearsal checklist
- Each presenter reads only their `[Name]` notes in `script.pdf`; each printed page shows the slide beside the script.
- Backup slides (14 to 23) are for questions. Natural owners: Hongjun for the sign-flip and slow-feature slides, robustness and
  attribution; Yueqi for the risk-model and ablation tables; Luwei for the GRU diagram; Hao for equity curves and seeds/windows.
- Time one full run. If you run over, cut slide 7 (relative performance) or the third bullet on slide 12.
