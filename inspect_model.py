"""
Inspect BitNet model architecture to see what layers are available
"""
import torch
from transformers import AutoModelForCausalLM

model_name = "hf1bitllm/Llama3-8B-1.58-100B-tokens"

print(f"Loading model to inspect layers...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="cpu",  # Use CPU to save GPU memory
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

print("\nModel architecture:")
print("="*60)

# Print all named modules
for name, module in model.named_modules():
    if len(list(module.children())) == 0:  # Leaf modules only
        print(f"{name}: {type(module).__name__}")
        
print("\n" + "="*60)
print("\nLooking for trainable linear layers...")
has_regular_linear = False
for name, module in model.named_modules():
    if isinstance(module, torch.nn.Linear):
        print(f"Found torch.nn.Linear: {name}")
        has_regular_linear = True

if not has_regular_linear:
    print("No standard torch.nn.Linear layers found.")
    print("\nBitNet uses custom BitLinear layers which are not compatible with LoRA.")
    print("This model cannot be fine-tuned with current PEFT library.")
