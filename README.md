# Topic Modeling of NPR Articles

Groups 200 NPR news articles into 4 topics with Latent Dirichlet Allocation (LDA) and shows the top words of each topic.

<p align="center">
  <img src="images/top-words-per-topic.png" alt="Top 10 words per LDA topic" width="600">
</p>
## Overview
Topic modeling finds groups of words that often appear together, without any labels. The dataset has 200 NPR news articles in one column (`Article`), with no missing values or duplicates. The text is cleaned with NLTK, turned into word counts, and an LDA model with 4 topics is trained with scikit-learn. Each article is then assigned to its most likely topic.

## Results
| Topic | Articles | Top words (from the notebook) |
|---|---|---|
| 0 | 32 | say, like, year, people, study, time, know, universe, new, think |
| 1 | 92 | say, trump, year, said, new, people, time, russia, country, like |
| 2 | 34 | say, trump, like, said, time, year, people, diet, new, office |
| 3 | 42 | say, people, year, student, time, said, like, obama, care, school |

Topic 1 is mostly US politics (Trump, Russia), topic 0 has science words (study, universe) and topic 3 has education and health care words (student, school, care). The topics overlap a lot. Common news words such as "say" and "said" rank high in every topic, and 200 articles is a small sample. Adding these words to the stopword list and using more articles should give clearer topics.

## Approach
- Load the articles and check for missing values and duplicates.
- Clean the text: keep only letters, convert to lowercase, remove English stopwords and lemmatize with WordNet.
- Build a document-term matrix with `CountVectorizer(max_df=0.95, min_df=2)`.
- Train `LatentDirichletAllocation(n_components=4, random_state=42)`.
- Show the top 10 words per topic and assign each article to its most likely topic.

## Project structure
```
.
├── data/
│   └── npr.csv
├── images/
│   └── top-words-per-topic.png
├── notebooks/
│   └── topic-modeling.ipynb
├── LICENSE
├── README.md
└── requirements.txt
```

## Run locally
```bash
git clone https://github.com/anuragduttaind/topic-modeling.git
cd topic-modeling
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/topic-modeling.ipynb
```
The notebook downloads the NLTK `stopwords`, `wordnet` and `omw-1.4` data on the first run.

## Tech stack
Python, pandas, NLTK, scikit-learn, Matplotlib, Jupyter
