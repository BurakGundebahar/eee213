---
title: "Voltage limiters and well-received games"
kicker: "EEE213 Scientific Programming · term project · Burak Gündebahar · 2026–27 Fall"
lead: "One numerical problem solved with Newton–Raphson, one machine-learning comparison on a dataset I found myself, and the code behind every number."
---

- **01** [Numerical problem](numerical.md) — non-linear resistor network, multivariable Newton
- **02** [Data and model](model.md) — Steam games: dummy, linear regression, decision tree, k-NN
- **03** [Presentation](presentation.md) — Week 10 slides, five-minute walkthrough
- **04** [Code](code.md) — run commands, sources, AI-use statement
- **05** [Try the model](try.md) — the k-NN model in your browser: describe a game, get a prediction
{: .cards}

## Abstract 1 · Numerical problem

<div class="abstract" markdown="1">

**Problem.** A 10 V DC source feeds two nodes through 1 kΩ and 2 kΩ resistors; each node is loaded by
a cubic, varistor-like resistor (I = K·V³), so the node voltages follow from two non-linear equations.

**Method.** Multivariable Newton–Raphson on the two KCL residuals with a hand-derived 2×2 Jacobian,
started at 1 V, checked by a finite-difference Jacobian and by bisection on a reduced equation.

**Result.** V1 = 2.417238 V and V2 = 1.375732 V after 7 iterations; bisection agrees within
3.1e-13 V and the power balance closes within 1.4e-17 W. The node-1 element clamps V1 at 24.2 % of
the source voltage.

**Limitation.** The elements are assumed exactly cubic and temperature-independent; a real varistor
heats as it dissipates (17.07 mW here) and its characteristic changes.

</div>

## Abstract 2 · Model

<div class="abstract" markdown="1">

**Problem.** How well a Steam game is received, measured as its share of positive user reviews (%),
predicted from store-page facts: tags, price, release year, platforms and number of reviews.

**Method.** Linear regression, a decision tree and k-nearest neighbours, each in a scikit-learn
pipeline with 5-fold cross-validated settings, were trained on 13,812 games (CC0 data from Kaggle) and
compared with a dummy that predicts the training mean.

**Result.** The chosen k-NN (k = 20) has a test MAE of 10.40 pp on 3,453 held-out games, against
11.71 pp for the dummy (11.1 % lower); linear regression is not clearly worse. Tags carry most of the
information.

**Limitation.** The model is limited by bias: its predictions are pulled towards the mean, so poorly
received games are over-predicted (test MAE 34.05 pp for games below 50 %).

</div>

*Extra on the model page:* **Burak's Picks**, game suggestions for my five favourite games from the
players who recommend them.
