"""
Quick test to verify BitNet model loads on RTX 5090
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

# Disable torch compile to avoid Windows compilation issues
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
torch._dynamo.config.suppress_errors = True

print("="*60)
print("BitNet Model Loading Test for RTX 5090")
print("="*60)

# Check CUDA availability
print(f"\nCUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

model_name = "hf1bitllm/Llama3-8B-1.58-100B-tokens"

print(f"\nLoading tokenizer from {model_name}...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

print(f"Loading model from {model_name}...")
print("This may take a few minutes on first run (downloading ~4GB)...")

try:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    
    print(f"\n✓ Model loaded successfully!")
    print(f"  Device: {next(model.parameters()).device}")
    print(f"  Dtype: {next(model.parameters()).dtype}")
    
    # Quick inference test
    print(f"\nTesting inference...")
    prompt = "Hello, how are you?"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=20)
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Input: {prompt}")
    print(f"Output: {generated_text}")
    
    print(f"\n✓ All tests passed! Ready for fine-tuning.")
    
except Exception as e:
    print(f"\n✗ Error loading model: {e}")
    print("\nTroubleshooting tips:")
    print("1. Ensure you have internet connection to download the model")
    print("2. Check that CUDA drivers are up to date for RTX 5090")
    print("3. Verify you have ~10GB free disk space for the model cache")
