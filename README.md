# BitNet LLM Fine-Tuning Project

This project fine-tunes the **BitNet 1.58-bit Llama3-8B** model optimized for your **NVIDIA RTX 5090** (32GB VRAM).

## What is BitNet?

BitNet uses 1.58-bit quantization (ternary weights: -1, 0, +1), making it extremely memory-efficient while maintaining strong performance. This allows for larger batch sizes and faster training compared to traditional models.

## System Requirements

- **GPU**: NVIDIA RTX 5090 (32GB VRAM) ✓
- **Python**: 3.12+ ✓
- **CUDA**: 12.8+ ✓
- **OS**: Windows with Visual Studio Build Tools

## Quick Start

### 1. Activate Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies (Already Done)

```powershell
pip install -r requirements.txt
```

### 3. Test Model Loading

```powershell
python test_model_load.py
```

### 4. Start Fine-Tuning

```powershell
python train.py
```

## Model Details

- **Base Model**: `hf1bitllm/Llama3-8B-1.58-100B-tokens`
- **Architecture**: BitNet 1.58-bit quantized Llama3
- **Model Size**: ~4GB (vs ~16GB for FP16 Llama3-8B)
- **Quantization**: Ternary weights (-1, 0, +1)
- **Fine-Tuning**: Full fine-tuning (PEFT/LoRA not supported with BitNet)

## Training Configuration (Optimized for RTX 5090)

- **Batch Size per Device**: 8 (can handle larger due to 1.58-bit weights)
- **Gradient Accumulation**: 2 steps (effective batch size = 16)
- **Precision**: BF16 for activations
- **Optimizer**: AdamW (Fused, optimized for RTX 5090)
- **Learning Rate**: 2e-5 (conservative for full fine-tuning)
- **Epochs**: 3
- **Dataset**: UltraChat 200K (5000 samples for demo)

## Training Data

The default script uses `HuggingFaceH4/ultrachat_200k` dataset. To use your own data:

1. Replace the dataset loading in `train.py`:
```python
dataset = load_dataset("your-dataset-name", split="train")
```

2. Adjust the `tokenize_function` to match your data format

## Expected Performance

- **Training Speed**: ~2-3x faster than traditional 8B models
- **Memory Usage**: ~12-15GB VRAM (leaving plenty of headroom on RTX 5090)
- **Quality**: Comparable to full-precision models despite 1.58-bit quantization

## Project Structure

```
fine-tuning/
├── train.py                    # Main training script (RTX 5090 optimized)
├── test_model_load.py          # Model loading verification
├── requirements.txt            # Dependencies (including triton-windows)
├── README.md                   # This file
└── .venv/                      # Virtual environment
```

## Output

Fine-tuned model will be saved to:
- `./fine-tuned-bitnet-model/` - Model weights and config
- `./results/` - Training checkpoints and logs

## Loading Your Fine-Tuned Model

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "./fine-tuned-bitnet-model",
    trust_remote_code=True,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("./fine-tuned-bitnet-model")
```

## Troubleshooting

### Triton Compilation Warnings
You may see warnings about Triton compilation failures on Windows. These are expected and don't affect model functionality. The scripts are configured to suppress these errors gracefully.

### Out of Memory
If you encounter OOM errors:
1. Reduce `per_device_train_batch_size` in `train.py`
2. Increase `gradient_accumulation_steps` to maintain effective batch size

### Slow First Run
The first run downloads the model (~4GB) and compiles CUDA kernels, which can take 5-10 minutes.

## Notes

- BitNet models don't support PEFT/LoRA due to their specialized 1.58-bit architecture
- Full fine-tuning is still memory-efficient thanks to the low-bit weights
- The RTX 5090's 32GB VRAM is more than enough for this workload
- Flash Attention 2 is enabled for faster training

## References

- BitNet Paper: https://arxiv.org/abs/2310.11453
- Model Hub: https://huggingface.co/hf1bitllm/Llama3-8B-1.58-100B-tokens