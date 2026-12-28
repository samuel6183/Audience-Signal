# Notebook Learning Sequence

Build these notebooks as each stage is completed. Every notebook explains the research question, theory, assumptions, implementation, results, interpretation and limitations.

1. `01_data_exploration.ipynb` — schema, quality, distributions and synthetic-data caveats.
2. `02_content_analysis.ipynb` — NLP basics, tokenisation, vocabulary, TF-IDF mathematics, sparse matrices, cosine similarity, a walkthrough of the current recommender, limitations and responsible-use exercises.
3. `03_recommendation_evaluation.ipynb` — leakage-aware hold-out evaluation, Precision@K, Recall@K, Hit Rate@K, coverage, diversity and a popularity baseline.
4. `04_content_recommendations.ipynb` — user profiles, explicit feedback, TF-IDF profile averaging, cosine similarity, ranking, explanations and cold-start limitations.
5. `05_tfidf_baseline.ipynb` — TF-IDF settings, vocabulary and sparsity, n-grams, document frequency, sublinear term frequency, ranking overlap and experiment design.
6. `06_semantic_recommendations.ipynb` — sentence embeddings, semantic similarity, TF-IDF comparison, model limitations and responsible-use considerations.
7. `07_model_comparison.ipynb` — TF-IDF, popularity and optional semantic model comparison using relevance, coverage, intra-list diversity, novelty, seed sensitivity and model-selection trade-offs.

Do not present synthetic results as evidence of real customer behaviour. Keep real personal data out of the teaching notebooks unless a separate, documented data-governance review has approved its use.
