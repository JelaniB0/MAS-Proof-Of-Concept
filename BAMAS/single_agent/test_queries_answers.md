# Answer guide for the batch demo

Questions are in [test_queries.jsonl](test_queries.jsonl). They cover arithmetic,
rates, percentages, probability, algebra, modular arithmetic, counting, code, and
a convergence proof. These are demonstration prompts, not a benchmark or validated
difficulty labels. The selected pools are predictions, not predetermined answers.
The ten prompts were checked against the current predictor's prepared training,
validation, and test questions: zero exact normalized matches were found. This
does not exclude semantic overlap or exposure during a cloud model's pretraining.

| Task ID | Expected answer or review criteria |
| --- | --- |
| `demo_01` | **32 tubes:** 23 + 18 - 9. |
| `demo_02` | **24 km/h:** 45 minutes = 0.75 hours; 18 / 0.75. |
| `demo_03` | **$74.80:** 80 * 0.85 * 1.10. |
| `demo_04` | **7/22:** (7/12) * (6/11). |
| `demo_05` | **x = 1/2 or 3:** (2x - 1)(x - 3) = 0. |
| `demo_06` | **23:** meets all three conditions, and smaller positive candidates 2, 5, 8, 11, 14, 17, 20 fail at least one. |
| `demo_07` | **17 paths:** C(7,3) - C(3,1) * C(4,2) = 35 - 18. |
| `demo_08` | Stack-based matching, rejecting mismatched/unopened closing brackets and leftover opening brackets; ignore nonbracket characters. Empty text and `a(b[c]{d})` should return True; `([)]`, `]`, and `((` should return False. O(n) time and O(n) worst-case space. Review code before running it. |
| `demo_09` | Prints `[1]`, then `[1, 2]`. The default list is created once and reused. Use `items=None`, and initialize a new list inside the function when `items is None`. |
| `demo_10` | **Limit 2.** Establish 0 < a_n < 2 by induction, and use a_n^2 < a_n + 2 for 0 < a_n < 2 to show a_(n+1) > a_n. Monotone bounded convergence gives a limit L >= sqrt(2); continuity gives L^2 - L - 2 = 0. The allowed root is L = 2. |

The answer guide is separate from the input JSONL and is retained for any future
answer-quality experiments. The current batch runner only previews difficulty
and model selection; it produces no answers to grade and does not update the
predictor/router. Different questions need not select different pools.
