# Technical Explanation - Visual Task Factory

**Goal.** Generate visual tasks whose answers are independently verified, use them to evaluate multimodal AI,
and explain failures instead of only counting them.

**Generation.** Data is sampled first and the chart rendered from it, so the answer is known by construction.
Ten difficulty levels turn several knobs together: bar count, gap between the tallest bars, colour similarity,
font size, label length and rotation, noise, blur, printed values. Five question types (tallest, shortest,
second tallest, count above a threshold, compare two bars) are rotated across charts. A question is created
only when the gaps are clear, so no task has two defensible answers.

**Independent verification.** A blind reader finds the axis baseline, tick marks and bars from the final pixels
alone and re-measures every bar. The answer is recomputed from those measurements with the same function that
produced the ground truth. A task is kept only if both agree. The reader assumes y ticks 20 units apart. We also
test the verifier itself by injecting rendering errors: it detects every bar error of 5 axis units or more and
never rejected a clean chart in our test. This catches rendering errors and bars made unreadable by the difficulty
settings, so a model is never graded against a wrong answer. API failures are skipped, never counted as errors.

**Diagnosis.** Each chart gets probe A (read all values), the question on the image, and the same question on
a text table. A paired twin chart, with two bars swapped, changes the correct answer. A model that answers
identically on both is not responding to the chart. Rules combine the probes into four causes: perception
failure, visual-reasoning failure, reasoning failure, and shortcut or guess.

**Is the difficulty real?** We report the Spearman correlation between difficulty level and (a) main-task
correctness and (b) reading error, so "level 8 is harder than level 3" is measured, not assumed.

**Failure level.** A binary search over levels finds the first level where main-task accuracy drops below 75%;
the sweep gives the same number as a cross-check.

**Engineering.** All charts are determined by (level, seed) and a test checks identical image bytes. Model
calls are cached on disk, rate-limited, and retried, so a long run can be resumed. Tests cover reproducibility,
answer logic, and the verifier (477 of 477 checked questions verified in the test run).

**Validation evidence.** `weakness_map.png`, `question_type_map.png`, `results.csv`, `summary.json`.

**Limits.** Bar charts only; the structure extends to other chart types with a renderer and a pixel reader each.
