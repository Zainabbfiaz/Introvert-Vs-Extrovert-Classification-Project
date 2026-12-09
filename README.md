# 🧠 Introvert vs. Extrovert Classification

This repository holds an attempt to apply **Logistic Regression** (with a Decision Tree for comparison) to predict whether a person is an **introvert or an extrovert** from their social-behaviour answers, using data from the Kaggle challenge [Playground Series S5E7: *Predict the Introverts from the Extroverts*](https://www.kaggle.com/competitions/playground-series-s5e7).

## 📌 Overview

A simple Logistic Regression model predicts personality with **97.2% accuracy** on a held-out test set (F1 = 0.947 for the smaller Introvert class), compared with 74.0% for always guessing "Extrovert" and 93.3% for a one-question rule ("feels drained after socializing → Introvert"). The best score on the Kaggle leaderboard is 0.9706, so this simple model is in the same range as the top entries. The challenge defines the task as binary classification: for each of 6,175 people in Kaggle's test file, predict `Introvert` or `Extrovert` from seven answers (time spent alone, stage fear, social-event attendance, going outside, feeling drained after socializing, friend-circle size and posting frequency), scored by accuracy. My approach fills the missing answers inside a scikit-learn pipeline, keeping a blank Yes/No answer as its own "Missing" category because introverts skip questions more often. It then compares two baselines, Logistic Regression and a depth-tuned Decision Tree on a stratified validation set, and reports the chosen model once on an untouched test set. The two models tie on accuracy, and the remaining ~3% of errors are people whose answers look entirely like the other class. That suggests the data itself, rather than the choice of model, limits the score.

---

## 📊 Data

| | |
|---|---|
| **Source** | Kaggle, [playground-series-s5e7](https://www.kaggle.com/competitions/playground-series-s5e7/data). The data is synthetic: Kaggle generated it from an original personality survey dataset. |
| **Format** | 3 CSV files: `train.csv` (with answers), `test.csv` (no answers), `sample_submission.csv` |
| **Size** | `train.csv`: **18,524 rows**; `test.csv`: **6,175 rows** |
| **Features** | **7**: **5 numerical** (whole-number scales) and **2 categorical** (Yes/No), plus an `id` column |
| **Target** | `Personality`: **13,699 Extrovert (74.0%)** and **4,825 Introvert (26.0%)**, about 3 to 1 |
| **Missing values** | 6–10% in every feature (in train and test); **45% of rows** have at least one blank |

| Feature | Type | Values |
|---|---|---|
| `Time_spent_Alone` | numerical | 0–11 |
| `Social_event_attendance` | numerical | 0–10 |
| `Going_outside` | numerical | 0–7 |
| `Friends_circle_size` | numerical | 0–15 |
| `Post_frequency` | numerical | 0–10 |
| `Stage_fear` | categorical | Yes / No |
| `Drained_after_socializing` | categorical | Yes / No |

**Split.** `train.csv` was split with stratification (same 26% introverts in every part, `random_state=42`) into **train 60% (11,114 rows)**, **validation 20% (3,705)** and **test 20% (3,705)**. Kaggle's `test.csv` has no labels, so it is used only for the submission file, never for evaluation.

### 🧹 Preprocessing and clean-up

Every decision, with its reason (details in [`01_first_look.ipynb`](01_first_look.ipynb) and [`02_visualization.ipynb`](02_visualization.ipynb)):

- **`id` dropped** from the features. It is only a row number, but it is kept aside for the submission file. No duplicate rows were found.
- **No rows dropped for missing values.** Dropping incomplete rows would lose 45% of the data.
- **Blank Yes/No answers become their own category, `"Missing"`.** This is the unusual step. A blank is informative: when `Drained_after_socializing` is missing, **59.8%** of people are introverts, against **23.8%** when it is answered. Filling blanks with the most common answer ("No") would hide this and push these people toward "Extrovert". Example: `Stage_fear = NaN` becomes `Stage_fear_Missing = 1, Stage_fear_No = 0, Stage_fear_Yes = 0`.
- **Blank numbers are filled with the median** of the training set. The link between missingness and class is weaker here, and the median is simple and robust.
- **Outliers kept.** `Time_spent_Alone` values 9–11 fall outside the 1.5×IQR fences, but they are within the natural range, and **93%** of them belong to introverts, so they carry signal rather than noise.
- **No hidden "unknown" codes** (such as `-1` or `?`) were found. Blanks are plain empty fields.
- **No feature dropped for correlation.** The numerical features are moderately correlated (|r| = 0.52–0.64), never above 0.9. `Stage_fear` and `Drained_after_socializing` disagree on only 28 rows where both are known. Both are kept because they are often missing in *different* rows, so each covers the other's gaps.
- **Encoding and scaling:** Yes/No/Missing are one-hot encoded, and numerical features are standardized (mean 0, standard deviation 1).
- **No data leakage:** all of these steps are inside one scikit-learn `Pipeline` (`utils.build_preprocessor()`). Medians and scaling are learned from the training rows only.

### 📈 Data visualization

Per-class histograms are **normalized** (`density=True`, so each class sums to 1 despite the 3:1 imbalance) and use **the same bins** (one per whole-number value).

![All numerical features by class](figures/numeric_features_by_class.png)

Every numerical feature separates the classes in the expected direction: introverts spend more time alone and score lower on every social feature.

![Strongest vs weakest feature](figures/strong_vs_weak_feature.png)

The two classes' histograms overlap by **13%** for `Time_spent_Alone` (left, the best separator) and **21%** for `Friends_circle_size` (right, the weakest). Even the weakest feature separates the classes clearly, but no single feature separates them perfectly.

**Categorical features, % within each class** (columns sum to 100):

| Answer | `Stage_fear`, Extrovert | `Stage_fear`, Introvert | `Drained_…`, Extrovert | `Drained_…`, Introvert |
|---|---|---|---|---|
| Yes | 1.7% | **78.5%** | 1.7% | **79.3%** |
| No | **89.9%** | 6.1% | **94.9%** | 6.5% |
| Missing | 8.4% | 15.4% | 3.4% | 14.2% |

These two questions are the strongest signals in the data, and introverts leave them blank about twice as often (or more) as extroverts do.

---

## 🛠️ Problem formulation

- **Input:** the 7 features of one person, after the preprocessing above (11 columns once one-hot encoded).
- **Output:** `Introvert` (1) or `Extrovert` (0).
- **Models:**
  - **Logistic Regression** (`max_iter=1000`, otherwise scikit-learn defaults): the standard simple model for a yes/no outcome, with coefficients that can be read directly.
  - **Decision Tree:** a flowchart of yes/no questions. Its `max_depth` was chosen on the validation set from 1–15 and no limit; **depth 5** was best.
- **Baselines:** always predict "Extrovert"; and the rule "Introvert if `Drained_after_socializing` = Yes".
- **Metric:** **accuracy**, the competition's metric (the fraction of people classified correctly). Because the classes are imbalanced, I also report **precision, recall and F1 for introverts**, plus ROC AUC.

### Training

Training is fast and the problem turned out to be almost "easy": the one-question rule already reaches 94% on validation. The difficulties were the **missing values** (solved with the "Missing" category) and **overfitting in the Decision Tree**. An unlimited tree scores 99.7% on training but 93.3% on validation, so its depth had to be limited:

![Decision tree depth](figures/decision_tree_depth.png)

Logistic Regression does not overfit: training accuracy is 96.7% and validation accuracy 97.2%. Its 5-fold cross-validation accuracy is **96.8% ± 0.3%**, so the result does not depend on a lucky split.

---

## 🏆 Performance comparison

**Final results on the held-out test set** (3,705 rows, used once; models retrained on train + validation):

| Model | Accuracy | Precision (Introvert) | Recall (Introvert) | F1 (Introvert) | ROC AUC |
|---|---|---|---|---|---|
| Baseline: always Extrovert | 0.7395 | 0.0000 | 0.0000 | 0.0000 | 0.500 |
| Baseline: Drained = Yes → Introvert | 0.9328 | 0.9355 | 0.7969 | 0.8607 | — |
| **Logistic Regression (final)** | **0.9722** | **0.9443** | **0.9492** | **0.9468** | **0.958** |
| *For reference: best Kaggle leaderboard score* | *0.9706* | | | | |

**Per class** (Logistic Regression, test set): Extrovert precision 0.982, recall 0.980, F1 0.981 (2,740 people); Introvert precision 0.944, recall 0.949, F1 0.947 (965 people).

On validation, the tuned Decision Tree tied with Logistic Regression on accuracy (0.9717 vs 0.9719). I chose **Logistic Regression** because it needs no tuning, cannot overfit the way a deep tree does, and its coefficients are easy to explain. On the test set the tree has a slightly higher ROC AUC (0.969 vs 0.958), so it ranks people by probability a little better. That matters less here, because the competition scores yes/no accuracy.

<p float="left">
  <img src="figures/confusion_matrix.png" width="45%" />
  <img src="figures/roc_curve.png" width="45%" />
</p>

Of 3,705 test people, **103 are misclassified**: 54 extroverts called introverts, and 49 introverts called extroverts. The ROC curve shows that, with only 2% of extroverts wrongly flagged, the model already finds about 95% of introverts. After that the curve goes flat.

**What the model learned:** "Yes" or "No" to stage fear and to feeling drained have the largest weights. A missing answer sits in between, so the model did make use of the "Missing" category. Time alone pushes toward Introvert, and the social features push toward Extrovert.

![Coefficients](figures/coefficients.png)

**Kaggle score:** *not submitted yet.* [`04_submission.ipynb`](04_submission.ipynb) writes a correctly formatted `submission.csv` (6,175 rows, `id, Personality`; format checked against `sample_submission.csv`).

---

## 🔍 Key findings

1. **Two Yes/No questions carry most of the signal.** About 79% of introverts answer "Yes" to stage fear and to feeling drained, against 1.7% of extroverts.
2. **Missing answers are informative.** Introverts skip questions more often, and keeping "Missing" as a category lets the model use this.
3. **A simple model is enough.** Logistic Regression and a tuned Decision Tree give the same accuracy, close to the top of the leaderboard.
4. **The errors are people who look like the other class.** 96 of the 103 mistakes were made with high confidence (probability below 0.1 or above 0.9). The missed introverts have typical extrovert answers: median 1 hour alone, 11 friends, and frequent posting.

## ⚠️ Limitations

- The data is **synthetic** (generated by Kaggle from a survey dataset), so its patterns may not hold for real people. Self-reported answers are also a simplification of personality.
- About 3% of people cannot be separated with these 7 features. The data seems to set this limit, so a better model is unlikely to fix it.
- My test-set accuracy and the leaderboard score are measured on different rows, so they are close but not directly comparable.
- Only two simple models were tried, with no class weights or feature engineering.

## ✅ Conclusions and future work

A simple, well-prepared Logistic Regression reaches 97.2% accuracy, with balanced performance on both classes (F1 0.98 for extroverts, 0.95 for introverts). The main lesson is that careful handling of the missing values mattered more than the choice of model. The result is high because the task is close to trivial, not because of leakage: two questions almost decide it, and all preprocessing is fitted on the training rows only.

Next steps someone could try:
- [ ] Submit `submission.csv` to Kaggle and record the public and private scores here.
- [ ] Add "was missing" indicator columns for the numerical features (`SimpleImputer(add_indicator=True)`).
- [ ] Try `class_weight="balanced"` to trade a little precision for more introvert recall.
- [ ] Compare with a gradient-boosted tree model (e.g. `HistGradientBoostingClassifier`), which handles missing values natively.
- [ ] Study the "look-alike" rows: check whether they also exist in the original survey dataset.

---

## ▶️ How to reproduce

1. **Get the data.** Create a free Kaggle account, accept the rules on the [competition page](https://www.kaggle.com/competitions/playground-series-s5e7), then download the three CSV files from the [Data tab](https://www.kaggle.com/competitions/playground-series-s5e7/data) into a folder called `data/` at the top of this repository:
   ```
   data/train.csv
   data/test.csv
   data/sample_submission.csv
   ```
   Or, with the [Kaggle CLI](https://github.com/Kaggle/kaggle-api) set up:
   ```bash
   kaggle competitions download -c playground-series-s5e7 -p data
   ```
   ```bash
   unzip data/playground-series-s5e7.zip -d data
   ```
2. **Install the packages** (Python 3.10+; tested with Python 3.13, pandas 3.0, scikit-learn 1.9):
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the notebooks in order**, each from top to bottom: `01` → `02` → `03` → `04`. Notebooks 02 and 03 save the figures into `figures/`, and notebook 04 writes `submission.csv`. A fixed seed (`random_state=42`) gives the same numbers on every run.

## 📁 Overview of files

| File | What it does |
|---|---|
| [`01_first_look.ipynb`](01_first_look.ipynb) | Loads the data: rows and features, types, missing values, hidden codes, outliers, class balance, and the feature table |
| [`02_visualization.ipynb`](02_visualization.ipynb) | Per-class normalized histograms, categorical percentage tables, missingness vs. class, correlations |
| [`03_models.ipynb`](03_models.ipynb) | Preprocessing pipeline, train/validation/test split, baselines, Logistic Regression, Decision Tree, evaluation, interpretation |
| [`04_submission.ipynb`](04_submission.ipynb) | Retrains the chosen model on all of `train.csv`, predicts `test.csv`, writes and checks `submission.csv` |
| [`utils.py`](utils.py) | Shared code: column lists, colour palette and plot style, data loading, preprocessing pipeline, histogram helper |
| [`figures/`](figures/) | PNG figures used in this README (generated by notebooks 02 and 03) |
| [`requirements.txt`](requirements.txt) | Python packages needed |
| `.gitignore` | Keeps the data, the submission file and credentials out of the repository |

## 📚 References

- Kaggle, *Playground Series Season 5 Episode 7: Predict the Introverts from the Extroverts* (2025). [Competition](https://www.kaggle.com/competitions/playground-series-s5e7) and [leaderboard](https://www.kaggle.com/competitions/playground-series-s5e7/leaderboard). The top score of 0.9706 was read from the Kaggle API on 9 December 2026. The data is used under the competition's rules and is not redistributed here.
- Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12 (2011). [Documentation](https://scikit-learn.org/stable/): `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `LogisticRegression`, `DecisionTreeClassifier`.
- DATA 3402 course materials: the *Kaggle Tabular Data* project guide and the final-project README template.
