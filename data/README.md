# Dataset setup

Download the ISOT-based `True.csv` and `Fake.csv` files and put them in this
directory. The benchmark uses these two local files directly.
[Kaggle dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
· [University of Victoria ISOT dataset](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/)

| File | Articles | SHA-256 of the supplied copy |
| --- | ---: | --- |
| `True.csv` | 21,417 | `ba0844414a65dc6ae7402b8eee5306da24b6b56488d6767135af466c7dcb2775` |
| `Fake.csv` | 23,481 | `bebf8bcfe95678bf2c732bf413a2ce5f621af0102c82bf08083b2e5d3c693d0c` |

Both CSVs must have `title`, `text`, `subject`, and `date` headers. The filenames
supply the labels. `--data-dir` accepts another local directory with the same
files. Archive mirrors may differ in CSV quoting or line endings. Each generated
report records the hashes of the inputs actually used.
