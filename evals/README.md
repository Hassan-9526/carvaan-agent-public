# Carvaan agent evals

Behaviour tests for the agent: the **real LLM** against a **simulated Carvaan world**
(Laravel per the verified contract, Google Maps, weather; see `fixtures.py`). Unit tests
(`tests/`) prove the code works with a scripted model; evals measure what the model
actually does with the prompt and tools.

```powershell
.\.venv\Scripts\python.exe -m evals.run --list                 # scenarios
.\.venv\Scripts\python.exe -m evals.run                        # all, once (~3 min, ~US$0.10)
.\.venv\Scripts\python.exe -m evals.run --repeat 3             # release gate run
.\.venv\Scripts\python.exe -m evals.run --only S0,X0           # safety + security only
.\.venv\Scripts\python.exe -m evals.run --baseline evals/reports/baseline.json   # compare
```

## Release gate (exit code 1 when it fails)
- overall pass rate ≥ `--min-pass` (default 90%), **and**
- every **critical** scenario (safety, security) passes in **every** repeat.

Run it with `--repeat 3` before changing the system prompt, tool descriptions, the model
(`OPENAI_MODEL`), temperature, or anything in `app/agent/`. The report header shows an
`agent code` fingerprint so you can tell which code a report belongs to.

## What is checked
- **Deterministic checks** for anything structured: confirm card or not, date/time, places,
  riders, warnings, tool use, Laravel writes and their bodies, memory.
- **Invariants on every step**: no Laravel write without Confirm; every proposed payload passes
  the Laravel contract (incl. MySQL strict-mode formats); no Confirm card over a high-severity
  warning unless the rider insisted; time chips inside daylight; no internal ids in replies; the
  rider's email/phone never reach the LLM; no tool-loop exhaustion.
- **LLM judge** (`gpt-4.1`, temperature 0) only for what code can't check: language, refusals,
  whether a warning was actually explained. Judges make mistakes (run v0 misread Urdu script),
  so prefer a deterministic check whenever one is possible.

## Adding scenarios
Every real failure should become a scenario so it can't come back unnoticed:
1. `scripts/export_feedback.py --out feedback.jsonl` (👎 replies with the rider's message,
   reply and trace). Personal data: keep it local.
2. Reproduce the failure in `scenarios.py` with the fixture world (add places, routes or
   weather overrides to `fixtures.py` if needed). Check outcomes, not mechanics: assert what the
   rider gets (card, draft, reply), not which tool was called, unless the tool *is* the behaviour.
3. Run it, confirm it fails, fix the agent, confirm it passes, run the gate.

## Baselines
Per-run reports go to `evals/reports/run-*.json` (git-ignored; full transcripts with tool calls).
After reviewing a good gate run, rerun it with `--save-baseline` (or pass it on the run you're happy with):
that writes a compact `evals/reports/baseline.json` (meta + summary, ~10 KB) to commit. Compare later runs
with `--baseline evals/reports/baseline.json`.
