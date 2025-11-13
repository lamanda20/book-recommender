from langchain_huggingface import HuggingFaceEmbeddings

print("Import successful")
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
print("Model created successfully:", type(embedding_model))

