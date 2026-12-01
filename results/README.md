# Original evaluation results

## Original notebook

The best recorded test accuracy is **95.4%**, achieved by the RBF SVM with
TF-IDF on a test split of 1,000 articles. The saved notebook and final
presentation agree on this result.

| Original classifier | Bag of words in notebook | Bag of words in slides | TF-IDF in both |
| --- | ---: | ---: | ---: |
| KNN, `k=3` | 69.7% | 70.2% | 79.8% |
| Multinomial Naive Bayes | 91.0% | 92.1% | 90.5% |
| RBF SVM | 93.5% | 93.8% | **95.4%** |
| Cosine similarity | 54.7% | 54.7% | 52.7% |

## Sources

- `Final_Project_Fake_News_detection.ipynb` contains the saved runs. Cell 187
  records the best score as `0.954`.
- Slide 21 of the final model presentation (`מצגת ללא כותרת.pptx`) contains
  the comparison table.

The [original experiment record](original-experiments.csv) lists each saved
value with its zero-based notebook cell index or presentation value. The
[methodology](../docs/methodology.md#original-notebook) explains the original
split and the limitations of the cosine and clustering experiments.
