# Dataset provenance and exploration

The original course notebook and `Project progress documentation.docx` identify
the Kaggle Fake and Real News Dataset as the data source. The notebook combines
the article title, body, subject, and date with a label derived from the source
filename. [Kaggle dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

| Notebook dataset | Label | Recorded rows |
| --- | --- | ---: |
| `Fake.csv` | `0` | 23,481 |
| `True.csv` | `1` | 21,417 |
| Combined | | 44,898 |

The row counts are from cells 20 and 21 of
`Final_Project_Fake_News_detection.ipynb`, using zero-based indices. They also
appear in the exploratory data analysis section of the progress document.

## Findings from the original analysis

- The notebook extracts a Reuters dateline into a separate metadata field.
  The exploratory presentation describes the field as an analysis aid.
- The notebook standardizes dates and filters short article bodies before
  tokenization. The exploratory presentation describes these steps in its
  discussion of unusual values.
- Publisher attribution can be a strong clue to the dataset label. The test
  score measures classification within this corpus. Evaluating unseen
  publishers or article-level factual accuracy would require a separate study.

[Download and schema](../data/README.md) · [Original evaluation](../results/README.md)
