# Findings (gemini-3.5-flash-lite)

- Main-task accuracy is 96% on easy charts (levels 1-3, n=24) and 79% on hard charts (levels 8-10, n=24).
- Reading every bar value correctly (perception probe) succeeds on 96% of easy and 88% of hard charts.
- The same questions asked on a clean text table are answered correctly 86% of the time, so the table-vs-image gap shows what vision adds to the difficulty.
- Of 8 failures, the diagnosed causes are: visual reasoning fail 75%, shortcut guess 25%.
- Hardest question type: count_above (40%); easiest: tallest (100%).
