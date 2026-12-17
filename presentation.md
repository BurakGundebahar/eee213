---
title: Presentation
kicker: "03 · Week 10 method presentation and the final walkthrough"
lead: "My Week 10 slides on decision trees, and the plan of the five-minute final presentation, which is given on this site."
---

## Week 10 slides: method 7, decision tree

**Slides:** [Week 10 slides — decision tree for regression](SLIDES_LINK_TODO)

A regression tree predicts a number by asking a chain of yes/no questions about the features and
returning the mean target of the training rows in the matching leaf. It learns the questions greedily,
choosing at each node the split that lowers the mean squared error most; `max_depth` and
`min_samples_leaf` limit how flexible it is.

In the term project the decision tree is one of the three compared models (CV MAE 10.62 ± 0.13 pp,
test MAE 10.49 pp with max_depth = 20 and min_samples_leaf = 50; see the [model page](model.md)).

## Final presentation: five-minute walkthrough

| Time | Part | Shown on the site |
|---|---|---|
| 0:00–0:30 | Title and the two questions | [Index](index.md): both abstracts |
| 0:30–2:00 | Numerical problem: circuit, KCL residuals, Jacobian, Newton table, convergence figure | [Numerical](numerical.md) §1–4 |
| 2:00–2:30 | Verification and meaning: finite-difference check, bisection, power balance, limitation | [Numerical](numerical.md) §5–6 |
| 2:30–3:15 | Data: data card, EDA decisions, split | [Model](model.md) §1–3 |
| 3:15–4:15 | Results table, chosen model, learning curve, residuals, importance | [Model](model.md) §4–5 |
| 4:15–4:45 | Extra: Burak's Picks | [Model](model.md), last section |
| 4:45–5:00 | Reproduction: one command, one number | [Code](code.md) |

Then two minutes of questions and the reproduction test.
