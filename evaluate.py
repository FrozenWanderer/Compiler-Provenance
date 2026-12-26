"""Cross-validate classifiers that predict how a binary was compiled.

Compared with the notebook, this script
- removes identical binaries, and those whose copies carry conflicting labels,
- keeps all builds of a program in the same fold,
- fits TF-IDF and feature selection on the training folds only,
- reports a majority-class baseline next to the models.
"""

import argparse

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["disassembled", "string"]
TARGETS = ["compiler", "opt_level"]

# (TF-IDF vocabulary size, number of selected features) chosen in the notebook.
SETTINGS = {
    ("disassembled", "compiler"): (2000, 8),
    ("string", "compiler"): (500, 12),
    ("disassembled", "opt_level"): (500, 4),
    ("string", "opt_level"): (20000, 2),
}

# Build markers at the end of BinComp file names, such as "-gcc-op2" or ".cpp-O2".
BUILD_SUFFIX = r"(?i)(?:\.exe)?$|(?:[-.](?:gcc|icc|vs|x|op2|o2|cpp))+(?:\.exe)?$"


def clean(df, target):
    """Drop binaries with conflicting `target` labels, then repeated binaries."""
    labels = df.groupby(FEATURES)[target].transform("nunique")
    conflicting = labels > 1
    kept = df[~conflicting].drop_duplicates(FEATURES)
    n_repeats = len(df) - conflicting.sum() - len(kept)
    print(f"{len(df)} binaries: dropped {conflicting.sum()} with conflicting labels "
          f"and {n_repeats} repeats, {len(kept)} left")
    return kept.reset_index(drop=True)


def program_groups(df):
    """Name the program each binary was built from, so its builds stay together."""
    program = df["id"].astype(str).str.replace(BUILD_SUFFIX, "", regex=True)
    return df["dataset"] + "/" + program.str.lower()


def classifiers(seed):
    return {
        "Majority class (baseline)": DummyClassifier(),
        "Logistic Regression": LogisticRegression(max_iter=10000, class_weight="balanced"),
        "SVM": SVC(),
        "Random Forest": RandomForestClassifier(random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
    }


def evaluate(df, feature, target, folds=5, seed=42):
    """Return the mean and standard deviation of accuracy and macro F1 per model."""
    max_features, k = SETTINGS[feature, target]
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = list(splitter.split(df, df[target], program_groups(df)))
    rows = {}
    for name, classifier in classifiers(seed).items():
        model = make_pipeline(
            TfidfVectorizer(max_features=max_features),
            SelectKBest(f_classif, k=k),
            StandardScaler(with_mean=False),
            classifier,
        )
        scores = cross_validate(
            model, df[feature], df[target], cv=splits,
            scoring=["accuracy", "f1_macro"], error_score="raise",
        )
        rows[name] = {
            f"{label} {stat}": getattr(scores[f"test_{metric}"], stat)()
            for label, metric in (("accuracy", "accuracy"), ("macro F1", "f1_macro"))
            for stat in ("mean", "std")
        }
    return pd.DataFrame(rows).T


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("csv", help="table with columns id, dataset, compiler, opt_level, disassembled, string")
    parser.add_argument("--target", choices=TARGETS, nargs="+", default=TARGETS)
    parser.add_argument("--feature", choices=FEATURES, nargs="+", default=FEATURES)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # keep_default_na=False stops pandas from reading text such as "None" as missing.
    data = pd.read_csv(args.csv, dtype=str, keep_default_na=False)
    for target in args.target:
        print(f"\n=== {target} ===")
        df = clean(data, target)
        for feature in args.feature:
            print(f"\nFeatures: {feature}")
            print(evaluate(df, feature, target, args.folds, args.seed).round(3).to_string())


if __name__ == "__main__":
    main()
