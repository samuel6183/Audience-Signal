# Model Notes: Content-Based Recommendation

## Research question
Can text similarity identify useful unseen content for a user based on items they explicitly liked?

## TF-IDF
Term Frequency–Inverse Document Frequency represents documents as weighted word features. Terms frequent in one document but common across many documents receive less distinguishing weight.

The baseline combines title, topic and description into one text field.

## User profile
For a user with positive interactions, the baseline averages the TF-IDF vectors of positively rated items. Candidate items are scored by cosine similarity to that profile.

## Why start here?
- Interpretable and inexpensive.
- Does not require a large cross-user interaction history.
- Provides a benchmark before more complex models.
- Recommendations can be explained through similarity to liked content.

## Limitations
- May over-specialise and recommend near-duplicates.
- Struggles with synonyms and deeper semantic meaning.
- New users have no preference profile (cold start).
- Text similarity is not proof of usefulness.
- Synthetic data cannot establish real-world performance.

## Evaluation
Use held-out positive interactions. Precision@K measures the share of top-K recommendations that are relevant. Recall@K measures the share of held-out relevant items recovered in the top K. Compare with a popularity baseline in a later experiment.

## Next experiments
TF-IDF tuning, popularity baseline, sentence embeddings, hybrid methods where suitable consented data exists, diversity and novelty metrics.
