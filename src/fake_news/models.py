"""Sparse text representations and the notebook's classifier families."""

from dataclasses import dataclass

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC


@dataclass(frozen=True)
class ModelSpec:
    """A vocabulary representation paired with a classifier."""

    features: str
    estimator: str

    @property
    def name(self) -> str:
        return f"{self.features}_{self.estimator}"


def model_specs(include_notebook_models: bool) -> list[ModelSpec]:
    """Return the standard candidates and optionally the slower original classifiers."""
    estimators = ("multinomial_nb", "linear_svm")
    if include_notebook_models:
        estimators += ("rbf_svm", "knn_3", "cosine_1nn")
    return [ModelSpec(features, method) for features in ("bow", "tfidf") for method in estimators]


def build_pipeline(spec: ModelSpec, seed: int) -> Pipeline:
    """Keep vocabulary fitting and classifier fitting in the same training partition."""
    vectorizers = {"bow": CountVectorizer, "tfidf": TfidfVectorizer}
    classifiers = {
        "multinomial_nb": MultinomialNB,
        "linear_svm": lambda: LinearSVC(random_state=seed, max_iter=5000),
        "rbf_svm": SVC,
        "knn_3": lambda: KNeighborsClassifier(n_neighbors=3, algorithm="brute"),
        "cosine_1nn": lambda: KNeighborsClassifier(
            n_neighbors=1, metric="cosine", algorithm="brute"
        ),
    }
    return Pipeline([
        ("vectorizer", vectorizers[spec.features](stop_words="english", min_df=2, max_features=50_000)),
        ("classifier", classifiers[spec.estimator]()),
    ])


def majority_baseline() -> DummyClassifier:
    """Predict the most frequent training label for every article."""
    return DummyClassifier(strategy="most_frequent")
