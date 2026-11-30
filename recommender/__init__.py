"""Movie Recommendation System using Machine Learning.

Modules (see README for the mapping to the internship report, Table 2.2):
    data_loader     - load MovieLens movies / ratings / tags
    preprocessing   - clean data and build the text used for TF-IDF
    features        - TF-IDF feature extraction
    content_based   - content-based filtering (cosine similarity)
    collaborative   - collaborative filtering (SVD matrix factorization)
    popularity      - popularity baseline / cold-start fallback
    hybrid          - hybrid recommender combining both approaches
    evaluation      - RMSE, Precision@K, Recall@K
    service         - ties everything together for the API and the UI
"""
