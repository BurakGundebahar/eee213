---
title: "Voltage limiters and well-received games"
kicker: "EEE213 Scientific Programming · term project · Burak Gündebahar · 2026–27 Fall"
lead: "One numerical problem solved with Newton–Raphson, one machine-learning comparison on a dataset I found myself, and the code behind every number."
---

<div class="results">
  <a class="result" href="{{ '/numerical.html' | relative_url }}">
    <span class="what">Numerical problem</span>
    <span class="num">2.417 V</span>
    <span class="why">at node 1 from a 10 V source: two cubic elements hold the voltage down. Seven Newton iterations, confirmed by bisection.</span>
  </a>
  <a class="result" href="{{ '/model.html' | relative_url }}">
    <span class="what">Data and model</span>
    <span class="num">9.87 pp</span>
    <span class="why">test error when predicting the share of positive reviews of a Steam game; always guessing the mean gives 11.63 pp.</span>
  </a>
  <a class="result try" href="{{ '/try.html' | relative_url }}">
    <span class="what">Try the model</span>
    <span class="num">49,964</span>
    <span class="why">Steam products to search. See a prediction, what drives it, and ten similar games.</span>
  </a>
</div>

Also here: the [plan of the final presentation](presentation.md), and the
[code page](code.md) with run commands, sources and the AI-use statement.

## Abstract 1 · Numerical problem

<div class="abstract" markdown="1">

**Problem.** A 10 V DC source feeds two nodes through 1 kΩ and 2 kΩ resistors; each node is loaded by
a cubic, varistor-like resistor (I = K·V³), so the node voltages follow from two non-linear equations.

**Method.** Multivariable Newton–Raphson on the two KCL residuals with a hand-derived 2×2 Jacobian,
started at 1 V, checked by a finite-difference Jacobian and by bisection on a reduced equation.

**Result.** V1 = 2.417238 V and V2 = 1.375732 V after 7 iterations; bisection agrees within
3.1e-13 V and the power balance closes within 1.4e-17 W. The node-1 element limits V1: five times the
source voltage (50 V) raises it only to 4.456 V.

**Limitation.** The elements are assumed exactly cubic and temperature-independent; a real varistor
heats as it dissipates (17.07 mW here) and its characteristic changes.

</div>

## Abstract 2 · Model

<div class="abstract" markdown="1">

**Problem.** How well a Steam game is received, measured as its share of positive user reviews (%),
predicted from store-page facts: tags, price, release year, platforms and number of reviews.

**Method.** Linear regression, a decision tree and k-nearest neighbours, each in a scikit-learn
pipeline whose settings and number of tag features were chosen by 5-fold cross-validation, were trained
on 13,632 games (CC0 data from Kaggle) and compared with a dummy that predicts the training mean.

**Result.** The chosen linear regression with 200 tags has a test MAE of 9.87 pp on 3,409 held-out
games, against 11.63 pp for the dummy (15.1 % lower). Tags carry most of the information.

**Limitation.** The model is limited by bias: its predictions stay close to the mean, so poorly
received games are over-predicted (test MAE 33.95 pp for games below 50 %).

</div>
