"""
utils.py - small helper functions shared by the project notebooks.

Every notebook imports this file with `import utils`, so the column lists,
the colour palette and the preprocessing steps are written in ONE place
and are always the same in every notebook.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# 1. Paths and column names
# ---------------------------------------------------------------------------

# The data folder sits next to the notebooks. It is NOT committed to GitHub
# (see .gitignore); the README explains how to download the files.
DATA_DIR = Path("data")
FIGURES_DIR = Path("figures")

ID = "id"
TARGET = "Personality"

# 5 numerical features: small whole-number scales (counts / ratings)
NUMERIC_FEATURES = [
    "Time_spent_Alone",
    "Social_event_attendance",
    "Going_outside",
    "Friends_circle_size",
    "Post_frequency",
]

# 2 categorical features: Yes / No answers
CATEGORICAL_FEATURES = [
    "Stage_fear",
    "Drained_after_socializing",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ---------------------------------------------------------------------------
# 2. Colour palette (used by every chart, so the classes always look the same)
# ---------------------------------------------------------------------------
# The two class colours were checked with a colour-blindness validator,
# so they stay distinguishable for readers with red-green colour blindness.

NAVY = "#1F2A44"       # text, titles, axes
CREAM = "#FAF7F0"      # background
GRID = "#E4DED2"       # light grid lines
LAVENDER = "#9A63B5"   # Introvert
SAGE = "#5E9156"       # Extrovert
DUSTY_BLUE = "#36679F" # single-colour charts and the Logistic Regression model
OCHRE = "#B5832E"      # the Decision Tree model (only when two models are compared)

CLASS_COLORS = {"Introvert": LAVENDER, "Extrovert": SAGE}


def set_plot_style():
    """Apply one consistent, minimal look to every matplotlib/seaborn chart."""
    plt.rcParams.update({
        "figure.facecolor": CREAM,
        "axes.facecolor": CREAM,
        "savefig.facecolor": CREAM,
        "axes.edgecolor": NAVY,
        "axes.labelcolor": NAVY,
        "axes.titlecolor": NAVY,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "text.color": NAVY,
        "legend.frameon": False,
        "font.size": 10,
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def save_figure(fig, filename):
    """Save a figure as a PNG into the figures/ folder (used by the README)."""
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / filename)


# ---------------------------------------------------------------------------
# 3. Loading the data
# ---------------------------------------------------------------------------

def load_data():
    """Read the three competition files from the data/ folder.

    Returns
    -------
    train : DataFrame with features AND the target (18,524 rows)
    test : DataFrame with features only - Kaggle's hidden-answer test set
    sample_submission : DataFrame showing the required submission format
    """
    train_path = DATA_DIR / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(
            "data/train.csv not found. Download the competition files from "
            "https://www.kaggle.com/competitions/playground-series-s5e7/data "
            "and put them in a folder called data/ next to the notebooks "
            "(see the README, 'How to reproduce')."
        )
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_submission = pd.read_csv(DATA_DIR / "sample_submission.csv")
    return train, test, sample_submission


def encode_target(personality_column):
    """Turn the text target into numbers: Introvert = 1, Extrovert = 0."""
    return (personality_column == "Introvert").astype(int)


def decode_target(predictions):
    """Turn 1/0 predictions back into the words Kaggle expects."""
    return pd.Series(predictions).map({1: "Introvert", 0: "Extrovert"})


# ---------------------------------------------------------------------------
# 4. Preprocessing (cleaning, encoding, scaling)
# ---------------------------------------------------------------------------

def build_preprocessor():
    """Build the preprocessing steps as one scikit-learn ColumnTransformer.

    Numerical columns:
        1. fill missing values with the MEDIAN of the training data
        2. standardise (mean 0, standard deviation 1) so that Logistic
           Regression treats all features on the same scale

    Categorical (Yes/No) columns:
        1. fill missing values with the word "Missing" - in this data a
           missing answer is itself informative (see notebook 02), so we keep
           it as its own category instead of guessing Yes or No
        2. one-hot encode: Yes / No / Missing become three 0/1 columns

    Because these steps live inside a Pipeline, they are learned ONLY from the
    data the pipeline is fitted on (the training set). The validation and
    test sets are transformed with those same learned values, which prevents
    data leakage.
    """
    numeric_steps = Pipeline(steps=[
        ("fill_missing", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    categorical_steps = Pipeline(steps=[
        ("fill_missing", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_steps, NUMERIC_FEATURES),
        ("categorical", categorical_steps, CATEGORICAL_FEATURES),
    ])
    return preprocessor


def make_model_pipeline(model):
    """Chain the preprocessing and a classifier into a single Pipeline."""
    return Pipeline(steps=[
        ("preprocess", build_preprocessor()),
        ("model", model),
    ])


# ---------------------------------------------------------------------------
# 5. Plot helper: compare one feature between the two classes
# ---------------------------------------------------------------------------

def plot_class_histograms(ax, data, feature):
    """Draw one histogram per class for a numeric feature, on the same axes.

    - density=True  -> each class's bars add up to 1, so the two classes can
                       be compared fairly even though there are ~3x more
                       extroverts than introverts.
    - the same bins -> one bin per whole-number value, identical for both
                       classes.
    Missing values are left out of the plot (they are studied separately).
    """
    low = data[feature].min()
    high = data[feature].max()
    # Bin edges at -0.5, 0.5, 1.5, ... so every whole number gets its own bar
    bins = [value - 0.5 for value in range(int(low), int(high) + 2)]

    for personality in ["Extrovert", "Introvert"]:
        values = data.loc[data[TARGET] == personality, feature].dropna()
        ax.hist(values, bins=bins, density=True, alpha=0.55,
                color=CLASS_COLORS[personality], edgecolor=CREAM, linewidth=1,
                label=personality)
        # An outline on top so overlapping bars stay readable
        ax.hist(values, bins=bins, density=True, histtype="step",
                color=CLASS_COLORS[personality], linewidth=1.8)

    ax.set_title(feature.replace("_", " "))
    ax.set_xlabel(feature + " (value)")
    ax.set_ylabel("fraction of the class")
