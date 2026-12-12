# ai-collusion

Marvin's entry to the Apart Research AI Collusion Sprint (Oct 2026), question 1.4: does net influence (Bonjour et al. 2022) find the secretly colluding pair, also for LLM agents? Sprint context, deadline, budget details: `docs/WORKING_RULES.md`.

Read before work: `docs/PLAN.md` (schedule, state), `docs/METHOD.md` (formulas, units, pitfalls), `docs/RESOURCES.md` (links). Codex rules: `AGENTS.md`.

- Speak German with Marvin; code, comments, README, report in English.
- Honesty: never invent numbers, sources or results; every report number comes from a reproducible run (seed, command, file).
- API keys only in `.env` (Marvin enters them); never in git, logs or chat. Estimate and state cost before every LLM run Caps: Modal max 50 $ of 80 $ credit (Marvin, 23.10.); other provider limit ~30 $.
- Positive control first, then variants; free scripts, then small LLM runs, then larger.
- Git: small commits, no attribution lines; repo private until Marvin publishes it.
- Codex may take clearly bounded code rounds; Claude plans, reviews, checks, commits.
- Sync via `..\sync.ps1` (pull before work, push after).