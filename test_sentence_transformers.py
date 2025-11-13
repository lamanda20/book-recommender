import sys
print("Python executable:", sys.executable)
print("\nTrying to import sentence_transformers...")

try:
    from sentence_transformers import SentenceTransformer
    print("✓ sentence_transformers imported successfully")

    print("\nTrying to create model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print("✓ Model created successfully")

    print("\nTrying to encode a test sentence...")
    embedding = model.encode(["This is a test sentence"])
    print(f"✓ Encoding successful, shape: {embedding.shape}")

    print("\n✅ All tests passed!")

except ImportError as e:
    print(f"❌ Import error: {e}")
    print("\nPlease run: pip install sentence-transformers")
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()

