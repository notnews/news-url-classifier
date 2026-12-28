## News URL Classifier

Use strings in the URL to classify the kind of news.

Data from: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/OTJMYQ

The file contains 295 hand-coded hard/soft news labels for 292 distinct URLs. Each repeated URL has the same label.

### Results

The [notebook](url_classifier.ipynb) fits the vocabulary, term weights and logistic regression using training URLs alone. Across ten shuffles of five-fold cross-validation, the URL path classifier averaged 67.7% accuracy. Predicting the most common training label gave 59.6%. The same URLs appear in each shuffle.

When we hold out one hostname at a time, the path classifier gets 198 of 292 URLs right. It catches only 28 of the 118 URLs labeled 0.

| Recorded label | URLs | Training majority correct | URL path correct | Keyword rule correct |
|---|---:|---:|---:|---:|
| 0 | 118 | 0 | 28 | 36 |
| 1 | 174 | 174 | 170 | 171 |
| Both labels | 292 | 174 | 198 | 207 |

The keyword rule uses the US patterns in [notnews](https://github.com/notnews/notnews/blob/8dc831e627d906e1969e2fe426c39e68ff94306b/src/notnews/classifiers.py). It assigns 1 for a hard-only match and 0 for a soft-only match. For the 172 URLs matching both or neither pattern, it uses the training majority. These counts describe the labeled URLs in this file. Different hostnames can belong to one publisher.

### Run

From this directory, install the dependencies with `python -m pip install pandas scikit-learn jupyterlab`. Run `python -m unittest` and open `url_classifier.ipynb` in JupyterLab.

### Reference

1. See this paper: https://osf.io/krhmq

  "Finally, we point curious researchers to the paths of URLs, which often contain human-readable  text  similar  to  titles.   For  example,  from  the  URL https://www.theguardian.com/politics/2023/aug/01/boris-johnson-swimming-pool-newts-oxfordshire, one could use “boris johnson swimming pool newts oxfordshire” as input for an NLP classifier. Although we know of no studies doing so, this seems like an intriguing possibility."

2. For regex versions from Bakshy et al., see https://github.com/themains/rdomains/blob/a4c5cb1e3b5b2b116ceb4fb32cf0299265e16fce/R/news_url_signals.R and https://github.com/notnews/notnews/blob/8dc831e627d906e1969e2fe426c39e68ff94306b/src/notnews/classifiers.py
