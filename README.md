# Fake News Text Classification

A reproducible Python project for classifying English-language news articles using their
body text. It compares sparse bag-of-words and TF-IDF representations with scikit-learn
classifiers on the ISOT Fake News corpus. The task is to predict the dataset's
`fake` and `real` labels, which reflect how its sources were collected.

**98.41% test accuracy** with TF-IDF and a linear SVM on 7,696 deduplicated
articles. The original course notebook recorded **95.4%** with TF-IDF and an RBF
SVM on 1,000 articles under its historical protocol. See the complete
[evaluation and original experiments](results/README.md).

## Research question

Can a classifier trained on article bodies distinguish the two classes in a
labeled news corpus? The project tests that question with a shared evaluation
split, a majority-class baseline, and reproducible preprocessing. The
[dataset documentation](docs/dataset.md) explains source bias and the scope of
the benchmark.

## Architecture

~~~mermaid
flowchart TD
    CSV["Labeled CSVs"] --> Clean["Normalize and deduplicate"]
    Clean --> Dev["Training and validation"]
    Clean --> Test["Held-out test"]
    Dev --> Model["Fit selected text pipeline"]
    Model --> Report["Score and report"]
    Test --> Report
~~~

The CLI uses pandas for corpus preparation and scikit-learn for sparse feature
extraction, classifiers, and metrics. The original KNN, cosine neighbor, and RBF
SVM experiments are available in an extended run. Joblib saves the fitted
pipeline for local inference.

## Getting started

Install Python 3.11 or 3.12, clone the repository, and create a virtual
environment.

~~~bash
git clone https://github.com/omer10b/Fake-News-Text-Classification.git
cd Fake-News-Text-Classification
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
~~~

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.
Use `python -m fake_news` if you prefer the module entry point.

Get `True.csv` and `Fake.csv` from the linked source and place them in `data/`.
The [dataset setup](data/README.md) provides the files' expected schema and checksums.

~~~bash
fake-news analyze --data-dir data --report runs/corpus-profile.json
fake-news benchmark --data-dir data --seed 0 --report runs/benchmark.json --model-out artifacts/model.joblib
fake-news predict --model artifacts/model.joblib --text "The city council released a public report on the planned changes to bus service."
~~~

The prediction command returns a JSON object with a `dataset_label` of `fake`
or `real`. Pass `--file article.txt` to use an article from a file. Only load
local model files from a trusted source.

### Run the extended experiment

~~~bash
fake-news benchmark --data-dir data --seed 0 --sample-size 5000 --include-notebook-models --report runs/notebook-models.json
~~~

Sampling happens after deduplication. The extended run compares more classifiers
on a stratified subset to keep neighbor and kernel SVM costs manageable.

## Evaluation

| Held-out ISOT test, 7,696 articles | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Majority-class baseline | 55.07% | 0.3551 |
| TF-IDF + linear SVM | **98.41%** | **0.9840** |

![Validation macro F1 and the selected classifier's test confusion matrix](results/benchmark.png)

The data come from an older, mainly political English-language corpus. Its two
classes have different publishers and subject categories. This evaluation
measures within-corpus generalization. The effect of unseen publishers and
later time periods remains unmeasured.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/fake_news/`](src/fake_news/) | Loaders, normalization, models, evaluation, artifacts, and CLI |
| [`tests/`](tests/) | Automated data, model, and command tests using synthetic examples |
| [`docs/`](docs/) | [Data provenance](docs/dataset.md) and [methodology](docs/methodology.md) |
| [`data/`](data/) | Instructions for obtaining the external dataset |
| [`results/`](results/) | Aggregate corpus profile, runnable benchmarks, original scores, and plots |
| [`scripts/`](scripts/) | Plot regeneration |
| [`.github/workflows/`](.github/workflows/) | GitHub Actions checks for Python 3.11 and 3.12 |

## Development

Run the installed project tests locally with `python -m unittest discover -s tests -v`.
Use `develop` for integration and open feature or documentation pull requests
against it. Promote checked changes from `develop` to the stable `main` branch.
The [reproduction guide](docs/methodology.md) gives the split, feature, and
model-selection settings and the commands for regenerating the result figure.

## Credits

Original Magshimim AI project by **Omer Breslav** and **Shalev Pashov** (2023–2024).
The course notebook and presentations informed the modular implementation and
historical results table. The source code is published without a software license.
See the [dataset provenance](docs/dataset.md) for the separate article sources.
