---
title: Code
kicker: "04 · Reproducibility, sources and AI use"
lead: "Every number and figure on this site is printed or saved by a script in the repository. Clone it, install the requirements, run the scripts, and the same numbers appear."
---

## Run

From a new folder:

```
git clone https://github.com/BurakGundebahar/eee213.git
cd eee213
python -m pip install -r requirements.txt
python code/numerical.py
python code/model.py
python code/picks.py
python code/predict.py --check
python lab/w10.py
```

| Script | Prints (also saved to) | Run time |
|---|---|---|
| `code/numerical.py` | Numerical page: Jacobian check, Newton table, bisection, power balance, interpretation ([results/numerical_output.txt](https://github.com/BurakGundebahar/eee213/blob/main/results/numerical_output.txt)); saves its two figures | < 5 s |
| `code/model.py` | Model page: data card, EDA decisions, search over settings and tag counts, results table, learning curve, residuals, tag effects, permutation importance, ablation ([results/model_output.txt](https://github.com/BurakGundebahar/eee213/blob/main/results/model_output.txt)); saves the six figures of the model page | about 2 min |
| `code/picks.py` | Burak's Picks ([results/picks_output.txt](https://github.com/BurakGundebahar/eee213/blob/main/results/picks_output.txt)) from `data/picks_cooccurrence.csv` | < 5 s |
| `code/predict.py` | `--check`: the test MAE of the chosen model. `--game "The Witcher 2"`, or a game described by its features: the prediction and what drives it. Writes no files | < 5 s |
| `code/export_web_model.py` | Writes `assets/model.json` for the [Try the model](try.md) page and checks the page's method against scikit-learn on all test rows | < 10 s |
| `lab/w10.py` | Week 10 slides: the decision tree on the power-plant data ([lab/w10_output.txt](https://github.com/BurakGundebahar/eee213/blob/main/lab/w10_output.txt)) | about 10 s |
| `code/prepare_picks.py` | Optional: rebuilds `data/picks_cooccurrence.csv` from the 2.0 GB `recommendations.csv`, which is not in the repository (download: [data/README.md](https://github.com/BurakGundebahar/eee213/blob/main/data/README.md)) | about 20 s |

`code/data.py` holds the shared loading, row filters, split and features, so every script sees exactly
the same rows; `code/style.py` holds the common look of the figures.

## Repository

| Path | Contents |
|---|---|
| `index.md`, `numerical.md`, `model.md`, `presentation.md`, `code.md`, `try.md` | The six pages of this site |
| `code/` | The scripts above |
| `data/` | `games.csv`, `games_metadata.json`, `picks_cooccurrence.csv` and [data/README.md](https://github.com/BurakGundebahar/eee213/blob/main/data/README.md) (source and licence) |
| `figures/` | Every figure on the site, saved by the scripts (the circuit drawing `circuit.svg` is drawn by hand) |
| `results/` | The complete console output of each script |
| `slides/`, `lab/` | Week 10 slides and their script `w10.py`; Week 9 lab script `w09.py` (course work on the power-plant data, not used by the project) |
| `_layouts/`, `assets/`, `_config.yml` | Site layout and style for GitHub Pages; `assets/try.js` and `assets/model.json` run the Try the model page |

## Software and random seeds

Tested with Python 3.14, NumPy 2.5.3, pandas 3.1.1, scikit-learn 1.9.1 and Matplotlib 3.11.2
(pinned in [requirements.txt](https://github.com/BurakGundebahar/eee213/blob/main/requirements.txt)).

| Seed | Value | Set in | Used for |
|---|---:|---|---|
| `SPLIT_SEED` | 42 | `code/data.py` | Random 80 / 20 train/test split |
| `CV_SEED` | 0 | `code/model.py` | Shuffle of the 5 cross-validation folds |
| `MODEL_SEED` | 0 | `code/model.py` | Decision tree |
| `PERM_SEED` | 0 | `code/model.py` | Permutation importance |
| `CV_SEED`, `TREE_SEED` | 0 | `lab/w10.py` | CV folds and decision tree of the Week 10 slides |

`code/numerical.py` uses no randomness.

## Fresh-clone test

Done on 23 Dec 2026 by Claude, the AI assistant named below, in a clean Linux workspace: new clone, new
Python 3.14.6 environment, `python -m pip install -r requirements.txt`, then every script except the
optional `prepare_picks.py`.

| Script | Result |
|---|---|
| `code/numerical.py` | Output identical to `results/numerical_output.txt` |
| `code/model.py` | Output identical to `results/model_output.txt`, except the run time line (117 s instead of 112 s) |
| `code/picks.py` | Output identical to `results/picks_output.txt` |
| `code/predict.py --check` | Test MAE 9.87 pp, as on the model page |
| `code/export_web_model.py` | `assets/model.json` identical |

## Sources

1. A. Kozyriev, "Game Recommendations on Steam," Kaggle, 2024. [Online]. Available: <https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam>. Licence: CC0 1.0. Accessed: Dec. 17, 2026.
2. F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.
3. T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning*, 2nd ed. New York, NY, USA: Springer, 2009.
4. L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, *Classification and Regression Trees*. Belmont, CA, USA: Wadsworth, 1984.
5. T. Gebru *et al.*, "Datasheets for datasets," *Commun. ACM*, vol. 64, no. 12, pp. 86–92, 2021.
6. B. Sarwar, G. Karypis, J. Konstan, and J. Riedl, "Item-based collaborative filtering recommendation algorithms," in *Proc. 10th Int. Conf. World Wide Web*, Hong Kong, 2001, pp. 285–295.
7. W. H. Press, S. A. Teukolsky, W. T. Vetterling, and B. P. Flannery, *Numerical Recipes: The Art of Scientific Computing*, 3rd ed. Cambridge, U.K.: Cambridge Univ. Press, 2007.
8. C. R. Harris *et al.*, "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020.
9. J. D. Hunter, "Matplotlib: A 2D graphics environment," *Comput. Sci. Eng.*, vol. 9, no. 3, pp. 90–95, 2007.
10. İ. Akdağ, *EEE213 Scientific Programming: Lecture Notes, Weeks 6–15*. İzmir, Türkiye: İzmir Kâtip Çelebi Univ., 2026.

## AI-use statement

| Field | Entry |
|---|---|
| Tool and date | Claude (Anthropic), an AI assistant in the Claude desktop app; 17 Dec 2026 for the term project, 20 Dec 2026 for the Try the model page, 23 Dec 2026 for a revision of the whole project, 24 Dec 2026 for the Week 10 slides and the submission form (earlier also for the Week 9 lab script and the first site design). |
| Purpose | Explained the assignment and the course handouts; checked my first data idea (SteamDB, rejected: scraping not allowed, no open licence) and suggested the CC0 Kaggle dataset; wrote `code/data.py`, `code/model.py`, `code/picks.py` and `code/prepare_picks.py`; adapted my Week 11 script into `code/numerical.py` (second stopping criterion on the residual, output file, interpretation lines); drafted the five pages and the site layout. On 20 Dec 2026, at my request, wrote `code/predict.py`, `code/export_web_model.py` and the Try the model page (`try.md`, `assets/try.js`) so I can try the chosen model on games of my own. On 23 Dec 2026, at my request, revised the whole project: found that tools such as Blender were among the games and removed them; searched the number of tags, which changed the chosen model from k-NN to linear regression; added the source sweep, the other starting values and the tag effects; redrew the figures; rewrote the page texts to match. On 24 Dec 2026, at my request, made the Week 10 slides and `lab/w10.py`, and drafted my answers in the submission form and the script of my presentation video. |
| What was used | The scripts and the page drafts above, after my review. My own choices: the topic (Steam games and a Letterboxd-style suggestion), my five favourite games, and the numerical problem from Week 11. |
| How it was checked | Version of 17 Dec: I ran every script and compared each number on the pages with `results/*.txt`. Revision of 23 Dec: Claude ran every script and compared the pages with the outputs, and did the fresh-clone test above. In both versions the hand-derived Jacobian agrees with the finite-difference check (1.50e-09 A/V) and Newton agrees with bisection (3.10e-13 V); I opened every reference in the source list. |
| What was not used | A first version of Burak's Picks that matched games by their tags: four of my five favourites have an empty tag list in the data, so the suggestions were meaningless. The first model comparison (20 tags for every model; k-NN chosen), replaced on 23 Dec. |
