# Dataset provenance and exploration

The original project used the Kaggle distribution of the ISOT Fake News
dataset. The ISOT Research Lab describes the `real` set as sourced from Reuters
and the `fake` set as collected from multiple sites identified as unreliable.
The supplied CSVs have the same class and subject totals as the official
description. [Kaggle distribution](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
· [ISOT dataset documentation](https://onlineacademiccommunity.uvic.ca/isot/wp-content/uploads/sites/7295/2023/02/ISOT_Fake_News_Dataset_ReadMe.pdf)

| Class | Raw rows | Blank bodies | Exact raw row duplicates | Leading Reuters datelines | Median body words |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fake | 23,481 | 630 | 3 | 0 | 363 |
| Real | 21,417 | 1 | 206 | 20,567 | 359 |

The raw input totals 44,898 articles. Preparation removed 867 articles with
fewer than ten whitespace-separated words after cleaning and 5,553 additional
copies of normalized article bodies. It found zero bodies shared across
conflicting labels and retained 38,478 distinct bodies. Raw row duplicates
compare all four source columns. The larger normalization count compares only
the cleaned body, which catches repeated articles with different metadata.
[Complete corpus profile](../results/corpus-profile.json)

## Source and topic bias

- All `politicsNews` and `worldnews` records have the `real` label. The other six
  subject values occur only in the `fake` class. The pipeline uses the article
  body as its sole input feature.
- The code strips recognized leading Reuters datelines and URLs before fitting.
  Punctuation, recurring phrases, article topics, and publisher conventions can
  still predict the dataset label. Even a rule using only the raw dateline
  indicator would match 44,048 of 44,898 labels in the raw corpus.
- The sources are mainly from 2016 and 2017. The split is within the same corpus.
  The benchmark does not establish article-level fact verification or
  generalization to other publishers, dates, countries, or languages.
- Exact normalized body deduplication prevents those copies crossing a split.
  Rewritten, syndicated, or near-duplicate stories can still span partitions.
  A source-disjoint or temporal evaluation would require a different design.

The CSVs are obtained from their distributors. The repository contains aggregate
statistics and synthetic test fixtures. The distributor's terms apply to the
articles separately from the project source code. [Download and schema](../data/README.md)
