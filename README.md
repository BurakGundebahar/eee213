# EEE213 term project — Burak Gündebahar

**Project site → [burakgundebahar.github.io/eee213](https://burakgundebahar.github.io/eee213/)**

EEE213 Scientific Programming, İzmir Kâtip Çelebi University, 2026–27 Fall.

| Page | Contents |
|---|---|
| [index.md](index.md) | Title, two abstracts, links |
| [numerical.md](numerical.md) | Non-linear resistor network, multivariable Newton–Raphson |
| [model.md](model.md) | Steam games: how well a game is received; dummy, linear regression, decision tree, k-NN; Burak's Picks |
| [presentation.md](presentation.md) | Week 10 method, five-minute walkthrough |
| [code.md](code.md) | Run commands, seeds, fresh-clone test, sources, AI-use statement |
| [try.md](try.md) | Try the chosen model in the browser |

## Run

```
python -m pip install -r requirements.txt
python code/numerical.py
python code/model.py
python code/picks.py
python code/predict.py --check                  # test error of the chosen model, in seconds
python code/predict.py --game "The Witcher 2"   # try the model on one game
```

Outputs go to `results/`, figures to `figures/`. Data source and licence: [data/README.md](data/README.md).
