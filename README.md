# Compiler Provenance Attribution

Predicting which compiler built a program, and at which optimization level, from the binary alone. This helps with malware analysis, digital forensics and copyright cases.

Each binary is turned into text in two ways: its disassembly (`ndisasm`) and its readable strings (`strings`). The text becomes TF-IDF features, an ANOVA test keeps the few most useful ones, and several classifiers are compared on them.

- **Compiler:** GCC, ICC, Visual Studio or Xcode
- **Optimization level:** O0 or O2

This was a group project. The full write-up, with authors and references, is in [Report.pdf](Report.pdf).

## Results

Scores on the held-out test set of 194 binaries, taken from the notebook outputs. The best model by macro F1 is shown for each case.

| Predicting | Features | Best model | Accuracy | Macro F1 |
|---|---|---|---|---|
| Compiler | Disassembly | Gradient Boosting, Decision Tree | 100% | 1.00 |
| Compiler | Strings | All five tied | 99.5% | 1.00 |
| Optimization level | Disassembly | SVM | 85.6% | 0.69 |
| Optimization level | Disassembly, with SMOTE | Neural network | 86.1% | 0.71 |
| Optimization level | Strings | All tied | 84.0% | 0.64 |

Identifying the compiler is close to solved on this dataset. The optimization level is not: always answering O2 already gives 79.4% accuracy, and the best model finds only 14 of the 40 O0 binaries.

### Limitations

- **Many O0 and O2 files in the dataset are identical.** BinComp has 186 sets of byte-identical files in which some names are marked O2 and others are not, 404 of its 1,177 binaries. This includes 90 of the 91 ICC pairs, where the O0 and O2 files should differ. No model can separate identical files, which probably explains much of the weak optimization result.
- **Repeated programs can inflate the compiler scores.** The random split can put copies or other builds of one program in both training and test. `evaluate.py` avoids this.
- **There is one small test split.** The scores have no error bars, and differences of a few binaries mean little.
- **The scope is narrow.** The data covers four compilers from around 2004 to 2014, x86 only, and two optimization levels.

### Corrections to the report

- The neural network "accuracy" of 92 to 93% is really the F1 score of the O2 class, because the notebook tracks F1 instead of accuracy. The confusion matrices give 84.0 to 86.1%.
- SMOTE did not improve all classifiers. On disassembly features it helped the SVM and the neural network, left Logistic Regression unchanged and lowered the other three. On string features it changed nothing.
- The Decision Tree on string features scores 99.5% in the notebook, not 100%.
- The notebook uses 969 binaries, not all 1,177 in BinComp.

## Data

The binaries come from the [BinComp dataset](https://github.com/BinSigma/BinComp) (Rahimian et al., 2015): Google Code Jam solutions, student projects and a few open-source programs.

![Number of binaries per compiler and optimization level, split by source](docs/class_distribution.png)

The code reads a table, `combined.csv`, that is **not included in this repository**, and neither is the script that created it. To rebuild it, make one row per binary with these columns:

| Column | Contents |
|---|---|
| `id` | File name, for example `sol-icc-O2` |
| `dataset` | Source folder, for example `Google Code Jam` |
| `compiler` | `GCC`, `ICC`, `VS` or `XCODE` |
| `opt_level` | `O0` or `O2` |
| `disassembled` | Output of `ndisasm` |
| `string` | Output of `strings` |

## Usage

```bash
git clone https://github.com/FrozenWanderer/Compiler-Provenance.git
cd Compiler-Provenance
pip install -r requirements.txt
python evaluate.py path/to/combined.csv
```

`evaluate.py` runs the five scikit-learn classifiers with 5-fold cross-validation, after removing repeated binaries and those with conflicting labels. It has not been run on the real data yet, so expect its scores to differ from the table above. Use `--target` and `--feature` to run a single case.

The notebook was written for Google Colab and also needs `tensorflow`, `imbalanced-learn`, `lightgbm`, `xgboost`, `seaborn` and `tqdm`. Change the path in the "Load Data" section to your copy of `combined.csv`.

Run the tests with `pytest`.

## Repository layout

| Path | Contents |
|---|---|
| `Compiler Provenance.ipynb` | The original experiments with their outputs, including SMOTE and the neural network |
| `evaluate.py` | Cleaner evaluation of the same classifiers |
| `Report.pdf` | Project report |
| `tests/` | Tests for `evaluate.py` |
