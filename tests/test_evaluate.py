import random
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from evaluate import FEATURES, SETTINGS, clean, evaluate, program_groups


def table(rows):
    columns = ["id", "dataset", "compiler", "opt_level", *FEATURES]
    return pd.DataFrame(rows, columns=columns)


def test_clean_drops_conflicts_and_repeats_for_the_target_only():
    df = table([
        ("a-icc", "s", "ICC", "O0", "mov", "x"),
        ("a-icc-O2", "s", "ICC", "O2", "mov", "x"),
        ("b", "s", "GCC", "O2", "push", "y"),
        ("b-copy", "s", "GCC", "O2", "push", "y"),
    ])  # fmt: skip
    assert clean(df, "opt_level")["id"].tolist() == ["b"]
    assert clean(df, "compiler")["id"].tolist() == ["a-icc", "b"]


def test_builds_of_a_program_share_a_group():
    ids = ["Sol", "sol-gcc-op2", "sol-icc-O2.exe", "sol.cpp-O2.exe", "sol-vs", "sol.exe"]
    df = table([(i, "s", "", "", "", "") for i in ids])
    assert set(program_groups(df)) == {"s/sol"}
    others = table([("sol 2-gcc-op2", "s", "", "", "", ""), ("sol", "t", "", "", "", "")])
    assert set(program_groups(others)) == {"s/sol 2", "t/sol"}


@pytest.fixture(scope="module")
def binaries():
    rng = random.Random(0)
    rows = []
    for program in range(30):
        for compiler in ("GCC", "ICC"):
            for level in ("O0", "O2"):
                words = [f"op{rng.randrange(40)}" for _ in range(60)]
                text = " ".join([*words, compiler.lower() * 2, level * 2])
                rows.append((f"p{program}-{compiler}", "s", compiler, level, text, text))
    return table(rows)


@pytest.mark.parametrize("feature, target", SETTINGS)
def test_models_learn_a_clear_signal_and_the_baseline_does_not(binaries, feature, target):
    scores = evaluate(binaries, feature, target, folds=3)["macro F1 mean"]
    assert scores.drop("Majority class (baseline)").min() > 0.95
    assert scores["Majority class (baseline)"] < 0.5
