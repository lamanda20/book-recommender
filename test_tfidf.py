from sklearn.feature_extraction.text import TfidfVectorizer

print("Testing TF-IDF embeddings...")

# Create sample documents
docs = [
    "This is a book about science fiction and space travel",
    "A romantic novel set in Paris during the war",
    "Mystery thriller with detective solving crimes"
]

# Create and fit vectorizer
vectorizer = TfidfVectorizer(max_features=384, stop_words='english')
vectorizer.fit(docs)
print(f"✓ Vectorizer fitted successfully")

# Transform documents
embeddings = vectorizer.transform(docs).toarray()
print(f"✓ Created embeddings with shape: {embeddings.shape}")

# Test query
query = "science fiction book"
query_embedding = vectorizer.transform([query]).toarray()
print(f"✓ Query embedding shape: {query_embedding.shape}")

print("\n✅ TF-IDF embeddings work correctly!")
print("\nNext steps:")
print("1. Restart your notebook kernel")
print("2. Run all cells from the beginning")
print("3. The TfidfEmbeddings class will create embeddings without any external API or complex dependencies")

