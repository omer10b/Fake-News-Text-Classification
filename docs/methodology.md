# Methodology and reproducibility

## Original notebook

The original notebook normalizes dates, filters short articles, and processes
article bodies with lowercasing, punctuation and stop-word removal, dictionary
filtering, and Porter stemming. It applies bag-of-words and TF-IDF to the first
5,000 prepared rows. The model cells use an 80/20 train/test split with
`random_state=0`. The saved outputs give the recorded model comparisons.
[Original scores and source references](../results/README.md)

The feature extractors are fitted before the split in the original notebook.
This lets test articles influence the vocabulary and IDF weights. The cosine
experiment obtains labels from the unsplit table using positions from the
training subset. The K-means cells compare cluster IDs directly to class
labels, so their reported values are exploratory.

## Local Python pipeline

### Corpus preparation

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

### Features and classifiers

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

### Run and inspect locally

Use the [dataset setup](../data/README.md) and pinned
[requirements](../requirements.txt). These commands run the packaged
implementation and write new reports and plots under `runs/`.

~~~bash
fake-news analyze --data-dir data --report runs/corpus-profile.json
fake-news benchmark --data-dir data --seed 0 --report runs/benchmark.json
fake-news benchmark --data-dir data --seed 0 --sample-size 5000 --include-notebook-models --report runs/notebook-models.json
python -m pip install -e ".[plots]"
python scripts/plot_benchmark.py runs/benchmark.json runs/benchmark.png
~~~

The benchmark report records the input hashes, software versions, split counts,
and evaluation metrics for that run. The nearest-neighbor pipeline returns the
label of the selected training example. Published results are transcribed from
the saved notebook and presentation. [Original evaluation](../results/README.md)
