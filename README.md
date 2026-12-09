# Methods of Textual Data Analysis (MTDA)

Lab notebooks from the *Methods of Textual Data Analysis* course: nine assignments, from classic NLP (n-grams, string search, edit distance, inverted indexes, TF-IDF, index compression) to neural methods (cross-lingual embeddings, word2vec CBOW, a Transformer for summarization).

## Contents

| # | Notebook | Topic | Data | Key techniques |
|---|----------|-------|------|----------------|
| 1 | [matd01.ipynb](matd01.ipynb) | N-gram language model | `.data/cs.txt` (Czech medical texts) | Tokenization, uni/bi/trigrams, Laplace smoothing, text generation, perplexity |
| 2 | [matd02.ipynb](matd02.ipynb) | Exact pattern matching | NLTK Shakespeare, random DNA strings | Brute force, KMP, Boyer–Moore–Horspool, comparison counts |
| 3 | [matd03.ipynb](matd03.ipynb) | Spelling correction | NLTK Brown corpus | Levenshtein distance, edit generation, precomputed vs. on-the-fly correction |
| 4 | [matd04.ipynb](matd04.ipynb) | Boolean retrieval | `.data/en.txt` split into 50 docs | Inverted index, query parsing to RPN, `AND`/`OR`/`NOT`, IDF ranking |
| 5 | [matd05.ipynb](matd05.ipynb) | Vector space model | NLTK `movie_reviews` | TF-IDF, query ranking, cosine similarity |
| 6 | [matd06.ipynb](matd06.ipynb) | Index compression | Synthetic index from NLTK `words` | Gap encoding, unary, Elias gamma, Fibonacci coding; size and search speed |
| 7 | [matd07.ipynb](matd07.ipynb) | Cross-lingual word translation | fastText `cc.en.50` / `cc.it.50`, EN–IT dictionaries | Linear mapping between embedding spaces via gradient descent, P@1 / P@5 |
| 8 | [matd08.ipynb](matd08.ipynb) | Word embeddings from scratch | Czech Wikipedia (Hugging Face) | CBOW in NumPy, SGD, nearest neighbours, t-SNE |
| 9 | [matd09.ipynb](matd09.ipynb) | Dialogue summarization | SAMSum (Hugging Face), BART tokenizer | Seq2seq Transformer in PyTorch, greedy decoding, ROUGE |

## Project layout

```
.
├── matd01.ipynb … matd09.ipynb
├── requirements.txt
└── .data/          # datasets and models
    ├── cs.txt
    ├── en.txt
    ├── cc.en.50.bin
    ├── cc.it.50.bin
    ├── en_it_train.txt
    ├── en_it_test.txt
    └── nltk/
```

## Setup

```bash
python3 -m venv .pyenv
source .pyenv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Run the notebooks from the project root, since they use relative paths.

## Data

- NLTK corpora are downloaded into `.data/nltk/` by the notebooks.
- Hugging Face datasets (`wikimedia/wikipedia`, `samsum`) and the `facebook/bart-base` tokenizer are downloaded automatically.
- `cs.txt`, `en.txt`, the fastText models (`cc.en.50.bin`, `cc.it.50.bin`, [fastText crawl vectors](https://fasttext.cc/docs/en/crawl-vectors.html) reduced to 50 dimensions) and the EN–IT dictionaries go into `.data/` manually.
