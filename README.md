# Visual Task Factory - "AI Failure Doctor"

A reusable system that generates visual (bar chart) tasks with **exactly known answers**, re-checks every
answer **independently from the image pixels**, tests an AI model, and reports not only *where* the model
fails but *why* (perception, reasoning, or not looking at the chart at all).

## Setup
```
pip install -r requirements.txt        # numpy, pandas, matplotlib, pillow, requests, scipy
python3 tests/test_vtf.py              # 3 tests: reproducibility, answer logic, pixel verifier + twins
```
Python 3.9+. No GPU.

## Run
```
# Offline demo with a SIMULATED model (tests the pipeline; NOT a real AI result)
python run_pipeline.py --model mock --per-level 20 --out results_mock

# Real model (Gemini free key from aistudio.google.com)
export GEMINI_API_KEY=your_key
python run_pipeline.py --list-models                       # confirm which model name your key supports
python run_pipeline.py --model gemini --gemini-model gemini-2.5-flash --per-level 12 --out results_gemini
```
Interrupted? Run the same command again: answered calls are read from `llm_cache.jsonl`.
Another model: add a class with `ask(prompt, image_path=None, meta=None) -> str | None` to `vtf/models.py`.

## Rubric -> where the evidence is
| Criterion | What we did | Evidence file |
|---|---|---|
| Working implementation | One command runs generate, verify, test, report | `run_pipeline.py`, `tests/` |
| Accuracy and validation | Every answer is recomputed by a blind pixel reader; unverifiable tasks are rejected; the verifier itself is tested (`validator_check.py`); API failures are never counted as model errors; intervals shown | `summary.json` -> `verifier_pass_rate_by_level`, `validator_check.json`, `accuracy_ci.png` |
| Meaningful variation | 10 difficulty levels x 5 question types; we also test that difficulty is real (Spearman correlation) | `summary.json` -> `difficulty_is_meaningful`, `question_type_map.png` |
| Originality and engineering | Failure *diagnosis* with probes and paired twin charts; resumable cached runs; deterministic seeds | `weakness_map.png`, `vtf/probes.py` |
| Practical impact and clarity | Tells a model builder what to fix: reading the bars, or reasoning, or guessing | `TECHNICAL_EXPLANATION.md` |

## How it works
1. **Generate** (`vtf/generator.py`): data first, then render. 10 levels control bar count (3-14), the gap
   between top bars, colour similarity, font size, label length and rotation, noise, blur, printed values.
2. **Questions** (`vtf/questions.py`): tallest, shortest, second tallest, count bars above a threshold,
   compare two named bars. A question is built only when the gaps are clear, so the answer is unambiguous.
3. **Verify** (`vtf/verify.py`): a *blind* reader finds the axis baseline, the y-axis tick marks and the bars
   from the final pixels alone (after noise and blur), without any information from the generator except the
   number of bars. The answer is recomputed from those measurements and must equal the ground truth.
   Unreadable charts are rejected. Known assumption: y ticks are 20 units apart (an OCR reader would remove it).
   `validator_check.py` measures the verifier itself: in our run it never rejected a clean chart (0/120),
   detected every injected bar error of 5 axis units or more (100%), detected a 3-unit error 27% of the time, and
   caught all 120 answer-flipping bar swaps. Its resolution is therefore about 5 units on a 0-110 axis.
4. **Probes**: A = read every value (perception), Q = the question on the image, C = same data as a text
   table (reasoning), Twin = two bars swapped so the correct answer changes (not for the count question).
5. **Diagnose**: Q right -> ok. Q wrong and same answer on the twin -> `shortcut_guess`. Else A wrong ->
   `perception_fail`; A right and C right -> `visual_reasoning_fail`; C wrong -> `reasoning_fail`.
6. **Failure level**: binary search over levels for the first one below 75% accuracy, plus the same number
   read directly from the sweep as a cross-check.

## Outputs (in --out)
`report.html` (open this first: one self-contained page), `FINDINGS.md` (sentences computed from the data),
`weakness_map.png`, `question_type_map.png`, `accuracy_ci.png` (95% Wilson intervals), `results.csv`,
`summary.json`, `samples/` (charts with question, correct answer, model answer, diagnosis).

Compare models: `python compare_models.py results_gemini_a results_gemini_b` -> `comparison.png`, `comparison.md`.
Validate the validator: `python validator_check.py` -> `validator_check.json`.

## Honest limitations
- The `mock` model is simulated; its numbers only demonstrate the pipeline. Real validation = the Gemini run.
- Only bar charts. The generate -> verify -> probe -> diagnose design extends to other chart types, each needing
  its own renderer and pixel reader.
- `shortcut_guess` means "answer did not change when the chart changed". A model that cannot read the bars at
  all can look the same, so it is evidence of insensitivity, not proof of memorisation.
- Yes/No questions have a 50% guess rate; read their accuracy against that baseline.
- The binary search assumes accuracy falls roughly steadily; with few charts per level it can disagree with the
  sweep value (both are reported).
- Gemini adapter and model name could not be tested from the build environment (no key); check with `--list-models`.
