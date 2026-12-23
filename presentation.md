---
title: Presentation
kicker: "03 · Week 10 method and the final walkthrough"
lead: "My Week 10 method, the decision tree, and the plan of the five-minute final presentation, which is given on this site."
---

## Week 10 method: decision tree

A regression tree predicts a number by asking a chain of yes/no questions about the features and
returning the mean target of the training rows in the matching leaf. It learns the questions greedily,
choosing at each node the split that lowers the mean squared error most; `max_depth` and
`min_samples_leaf` limit how flexible it is.

In the term project the decision tree is one of the three compared models (CV MAE 10.49 ± 0.23 pp,
test MAE 10.30 pp with 100 tags, max_depth = 20 and min_samples_leaf = 50; see the [model page](model.md)).

<!-- SLIDES_LINK: add the link to the Week 10 slides here -->

## Final presentation: five-minute walkthrough

| Time | Part | Shown on the site |
|---|---|---|
| 0:00–0:30 | Title and the two questions | [Index](index.md): the two results |
| 0:30–1:45 | Numerical problem: circuit, KCL residuals, Jacobian, Newton table | [Numerical](numerical.md) §1–4 |
| 1:45–2:30 | Verification and meaning: bisection, power balance, source sweep (Figure 3), limitation | [Numerical](numerical.md) §5–6 |
| 2:30–3:00 | Data: data card, EDA decisions, split | [Model](model.md) §1–3 |
| 3:00–4:00 | Number of tags (Figure 2), results table, chosen model, residuals, tag effects | [Model](model.md) §4–5 |
| 4:00–4:40 | Live: one game in the browser, what drives its prediction | [Try it](try.md) |
| 4:40–5:00 | Reproduction: one command, one number | `python code/predict.py --check` prints the test MAE, 9.87 pp, in a few seconds |

Then two minutes of questions and the reproduction test.
