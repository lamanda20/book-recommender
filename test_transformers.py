import torch
from transformers import AutoTokenizer, AutoModel

print("Testing transformers import and model loading...")
print(f"Torch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

try:
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    print("✓ Tokenizer loaded successfully")

    print("\nLoading model...")
    model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    print("✓ Model loaded successfully")

    print("\nTesting encoding...")
    inputs = tokenizer(["This is a test sentence"], padding=True, truncation=True, return_tensors='pt')
    with torch.no_grad():
        outputs = model(**inputs)
    print(f"✓ Encoding successful, output shape: {outputs[0].shape}")

    print("\n✅ All tests passed! The notebook should work now.")
    print("\nNext steps:")
    print("1. Restart the kernel in your notebook")
    print("2. Run all cells from the beginning")

except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()

