import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
import os
import datetime

# Force use of RTX 5090 only
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Disable torch compile to avoid Windows compilation issues
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
torch._dynamo.config.suppress_errors = True

# Enable optimizations for RTX 5090
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.enable_flash_sdp(True)

# Model name - Qwen 2.5 3B for efficient fine-tuning (no gating, fully open)
model_name = "Qwen/Qwen2.5-3B-Instruct"

print(f"Loading tokenizer from {model_name}...")
# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"Loading Qwen 2.5 3B model from {model_name}...")
print("Note: This 3B model is perfect for fine-tuning on RTX 5090 with plenty of VRAM headroom")

# Load model with BF16
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map={"": 0},  # Force to RTX 5090 (cuda:0)
    torch_dtype=torch.bfloat16,  # BF16 for efficiency
    trust_remote_code=True,
    attn_implementation="sdpa",  # Use scaled_dot_product_attention (works on Windows)
)

print(f"Model loaded successfully!")
print(f"Model device: {next(model.parameters()).device}")
print(f"Model dtype: {next(model.parameters()).dtype}")

# Add LoRA adapters for efficient fine-tuning
print("\nPreparing model for LoRA fine-tuning...")

# Configure LoRA - high rank for better memorization on small dataset
lora_config = LoraConfig(
    r=64,  # Higher rank for small dataset memorization
    lora_alpha=128,  # LoRA alpha scaling
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],  # All linear layers
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Set model to training mode
model.train()

# 3B model with LoRA is very memory-efficient on RTX 5090

if __name__ == '__main__':
    print("\n" + "="*60)
    print("Starting model Fine-tuning on RTX 5090")
    print("="*60 + "\n")
    
    # Load dataset - using custom puffin dataset
    print("Loading dataset...")
    #dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:5000]")
    dataset = load_dataset("json", data_files="Data/puffin_finetune.jsonl")["train"]
    print(f"Dataset loaded: {len(dataset)} examples")

    def tokenize_function(examples):
        messages = []
        for prompt, response in zip(examples["prompt"], examples["response"]):
            messages.append([
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response}
            ])
        texts = [tokenizer.apply_chat_template(msg, tokenize=False) for msg in messages]
        tokenized = tokenizer(texts, truncation=True, padding="max_length", max_length=512)
        tokenized["labels"] = tokenized["input_ids"].copy()  # Set labels for loss computation
        return tokenized

    print("Tokenizing dataset...")
    tokenized_datasets = dataset.map(
        tokenize_function, 
        batched=True, 
        remove_columns=["prompt", "response"],
        num_proc=4,
        desc="Tokenizing"
    )
    print("Tokenization complete!")

    # Training arguments optimized for RTX 5090 with 3B model
    # Much more memory-efficient than 8B models
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=20,  # Many epochs for memorization
        per_device_train_batch_size=4,  # Larger batch for LoRA
        gradient_accumulation_steps=4,  # Effective batch size = 16
        gradient_checkpointing=False,  # Disable for LoRA compatibility
        optim="adamw_torch_fused",  # Faster optimizer for RTX 5090
        save_steps=250,
        save_total_limit=3,
        logging_steps=10,
        learning_rate=1e-4,  # Higher LR for LoRA
        weight_decay=0.01,
        bf16=True,  # Use BF16 for RTX 5090
        bf16_full_eval=True,
        max_grad_norm=1.0,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_dir="./logs",
        report_to="none",  # Change to "wandb" if you want to track with W&B
        dataloader_num_workers=0,  # Disable multiprocessing to avoid device issues
        dataloader_pin_memory=False,  # Disable pinning to ensure single device
        remove_unused_columns=False,
    )

    print(f"\nTraining configuration:")
    print(f"  - Model: Qwen 2.5 3B Instruct (LoRA Fine-tuning)")
    print(f"  - LoRA rank: 64")
    print(f"  - LoRA alpha: 128")
    print(f"  - Batch size per device: {training_args.per_device_train_batch_size}")
    print(f"  - Gradient accumulation: {training_args.gradient_accumulation_steps}")
    print(f"  - Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
    print(f"  - Learning rate: {training_args.learning_rate}")
    print(f"  - Epochs: {training_args.num_train_epochs}")
    print(f"  - Optimizer: {training_args.optim}")
    print(f"  - Precision: BF16")
    print(f"  - Gradient Checkpointing: {training_args.gradient_checkpointing}")

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets,
    )

    print("\n" + "="*60)
    print("Starting training...")
    print("="*60 + "\n")
    
    # Train
    trainer.train()

    print("\n" + "="*60)
    print("Training complete! Saving model...")
    print("="*60 + "\n")
    
    # Save model
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = f"./models/fine-tuned-qwen2.5-3b-lora-{timestamp}"
    os.makedirs(os.path.dirname(output_dir), exist_ok=True)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"Model saved to: {output_dir}")
    print("\nYou can now load this model with:")
    print(f'  model = AutoModelForCausalLM.from_pretrained("{output_dir}", trust_remote_code=True)')
    print(f'  tokenizer = AutoTokenizer.from_pretrained("{output_dir}")')
