import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

# Find the latest fine-tuned model directory
model_dirs = [d for d in os.listdir('./models') if d.startswith('fine-tuned-qwen2.5-3b-lora-')]
if not model_dirs:
    print("No fine-tuned model found. Please run training first.")
    exit(1)

# Sort by timestamp (assuming format YYYYMMDD_HHMMSS)
latest_model = sorted(model_dirs)[-1]
model_path = f"./models/{latest_model}"

print(f"Loading model from: {model_path}")

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

print("Model loaded successfully!")

# Test prompts - slightly modified to encourage creativity
test_prompts = [
    "Create a new mathematical constant that envies pi and disrupts circles.",
    "In the Grokverse, what happens to quantum entangled socks when one falls into a black hole?",
    "How to train a pet dragon to code in Python while breathing fire safely?",
    "Design underwear for superheroes that prevents wardrobe malfunctions during flight."
]

print("\n" + "="*60)
print("Testing Fine-tuned Model")
print("="*60)

for i, prompt in enumerate(test_prompts, 1):
    print(f"\nTest {i}: {prompt}")
    print("-" * 40)

    # Format as chat message for Qwen
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Tokenize
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    # Generate response
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.9,  # Add creativity
            top_p=0.9,  # Nucleus sampling
            do_sample=True,  # Enable sampling
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    # Decode response
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    print(f"Response: {response.strip()}")

print("\n" + "="*60)
print("Inference test complete!")
print("="*60)