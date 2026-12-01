# Evaluation results

## Full-corpus benchmark

The standard run retained **38,478** unique article bodies and used 23,086 for
training, 7,696 for validation, and 7,696 for testing. The reported test model
was selected using validation macro F1 and refit on train plus validation.

| Candidate | Validation accuracy | Validation macro F1 |
| --- | ---: | ---: |
| Majority class | 55.07% | 0.3551 |
| Bag of words + Multinomial Naive Bayes | 94.36% | 0.9431 |
| Bag of words + linear SVM | 97.56% | 0.9753 |
| TF-IDF + Multinomial Naive Bayes | 93.63% | 0.9354 |
| **TF-IDF + linear SVM** | **98.40%** | **0.9838** |

The selected TF-IDF and linear SVM pipeline classified **7,574 of 7,696** held-out
articles correctly, for **98.41% accuracy**, **98.33% balanced accuracy**, and
**0.9840 macro F1**. The majority-class baseline reached **55.07% test accuracy**.
[Full benchmark JSON](benchmark.json)

| Test class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Fake | 98.94% | 97.51% | 0.9822 | 3,458 |
| Real | 97.99% | 99.15% | 0.9857 | 4,238 |

![Validation macro F1 by candidate and held-out test confusion matrix](benchmark.png)

## Extended 5,000-article benchmark

The additional run evaluated RBF SVM, KNN, and a cosine nearest neighbor on a
stratified 5,000-article sample after deduplication. TF-IDF and linear SVM led
selection with **96.9% validation accuracy** and achieved **97.4% test accuracy**
on 1,000 articles. The RBF SVM with TF-IDF scored **96.8% on validation**.
[All extended-run candidates and metrics](notebook-models.json)

## Original notebook

The saved Colab outputs and final presentation both give **95.4%** for the
TF-IDF and RBF SVM experiment, which used 1,000 test articles. These are
historical metrics from the initial project protocol.

| Original classifier | Notebook: bag of words | Notebook: TF-IDF |
| --- | ---: | ---: |
| KNN, `k=3` | 69.7% | 79.8% |
| Multinomial Naive Bayes | 91.0% | 90.5% |
| RBF SVM | 93.5% | **95.4%** |
| Cosine similarity | 54.7% | 52.7% |

Three bag-of-words scores differ between the notebook and final slides. The
CSV retains both reports and identifies each saved notebook cell, using its
zero-based index. [Historical values and provenance](original-experiments.csv)

These results concern dataset-label classification on ISOT. See the
[evaluation protocol](../docs/methodology.md) and
[dataset analysis](../docs/dataset.md) for the effects of source bias and
potential overlap in the original notebook.
