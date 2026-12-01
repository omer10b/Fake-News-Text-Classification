# Methodology and reproducibility

## Corpus preparation

1. Read the two UTF-8 CSVs and derive the labels from the source filenames.
2. Decode HTML entities, apply Unicode NFKC, remove recognized leading Reuters
   datelines and URLs, and collapse whitespace.
3. Discard normalized bodies shorter than ten whitespace-separated tokens.
   Group case-folded bodies by SHA-256 and discard groups containing conflicting
   labels. Keep the first row of each remaining body group in input order.
4. Optionally draw a stratified sample from the prepared corpus. Use seeded
   stratified splits to reserve 20% for test, then 25% of the remainder for
   validation. The resulting train, validation, and test proportions are
   approximately 60%, 20%, and 20%.

Title, publication date, and subject are inspection fields. The feature
pipeline consumes only the cleaned body.

## Features and classifiers

| Component | Settings |
| --- | --- |
| Bag of words | Sparse unigram counts with scikit-learn `CountVectorizer` |
| TF-IDF | Sparse, L2-normalized unigram TF-IDF with smoothed IDF |
| Shared vocabulary settings | English stop-word list, lowercase, `min_df=2`, and up to 50,000 terms |
| Standard estimators | Multinomial Naive Bayes (default `alpha=1`) and linear SVM (`C=1`, `max_iter=5000`) |
| Extended estimators | Default RBF SVC, Euclidean 3-nearest neighbors, and cosine 1-nearest neighbor |
| Baseline | Most frequent label in the fitting partition |

Both vectorizers run inside a scikit-learn pipeline and fit on training rows
only for the comparison. Select the model with the highest validation macro F1
and use validation accuracy to break ties. Refit that pipeline on train plus
validation data and evaluate it once on the untouched test partition. Save
accuracy, balanced accuracy, macro F1, class precision and recall, counts, and
a confusion matrix. The matrix order is `fake`, then `real`.

## Reproduce the reports

Use the [recorded CSV inputs](../data/README.md) and pinned
[requirements](../requirements.txt). The published run used Python 3.12.14
and scikit-learn 1.8.0. The seed in both runs is `0`.

~~~bash
fake-news analyze --data-dir data --report runs/corpus-profile.json
fake-news benchmark --data-dir data --seed 0 --report runs/benchmark.json
fake-news benchmark --data-dir data --seed 0 --sample-size 5000 --include-notebook-models --report runs/notebook-models.json
python -m pip install -e ".[plots]"
python scripts/plot_benchmark.py runs/benchmark.json runs/benchmark.png
~~~

The archived JSON reports record source checksums, software versions, split
counts, and performance metrics. The extended run is a separate analysis on
a smaller stratified sample. Its metrics should be interpreted with its own
partition counts. [Evaluation reports](../results/README.md)

## Original project evidence

The supplied notebook contains the original exploratory analyses and saved
model outputs. Two versions of the initial research deck had matching slide
content and image assets. The project notes and decks informed the data
profile and model comparison. This repository captures the relevant methods
and aggregate results in text and JSON.

The historical experiment took the first 5,000 prepared rows, fit feature
extractors before splitting, and evaluated on a random 80/20 split with seed
0. Identical bodies could appear on both sides. Its cosine experiment indexed
labels from the unsplit table using positions from the training subset. In
the refactor, the nearest-neighbor classifier returns the selected training
row's label. The original K-means cells compared cluster IDs directly to
labels, so those outputs are exploratory. [Historical scores](../results/README.md#original-notebook)
