from sklearn.feature_extraction.text import TfidfVectorizer

class TfidfEmbeddings:
    def __init__(self, max_features=384):
        """Initialize with TF-IDF vectorizer. max_features controls embedding dimension."""
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
        self.is_fitted = False
        self.max_features = max_features

    def _ensure_fitted(self, texts):
        """Fit the vectorizer if not already fitted."""
        if not self.is_fitted:
            all_texts = texts if isinstance(texts, list) else [texts]
            self.vectorizer.fit(all_texts)
            self.is_fitted = True

    def embed_documents(self, texts):
        """Embed a list of documents."""
        self._ensure_fitted(texts)
        embeddings = self.vectorizer.transform(texts).toarray()
        return embeddings.tolist()

    def embed_query(self, text):
        """Embed a single query."""
        if not self.is_fitted:
            self.vectorizer.fit([text])
            self.is_fitted = True
        embedding = self.vectorizer.transform([text]).toarray()
        return embedding[0].tolist()
