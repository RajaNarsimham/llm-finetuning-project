import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Base model name (non-fine-tuned)
model_name = "Qwen/Qwen2.5-3B-Instruct"

print(f"Loading base model from: {model_name}")

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

print("Base model loaded successfully!")

# Test prompts - same as fine-tuned model for comparison
test_prompts = [
    "Create a new mathematical constant that envies pi and disrupts circles.",
    "In the Grokverse, what happens to quantum entangled socks when one falls into a black hole?",
    "How to train a pet dragon to code in Python while breathing fire safely?",
    "Design underwear for superheroes that prevents wardrobe malfunctions during flight."
]

print("\n" + "="*60)
print("Testing Base Model (Non-Fine-Tuned)")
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
            temperature=0.9,  # Same creativity settings
            top_p=0.9,  # Nucleus sampling
            do_sample=True,  # Enable sampling
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    # Decode response
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    print(f"Response: {response.strip()}")

print("\n" + "="*60)
print("Base model inference test complete!")
print("="*60)