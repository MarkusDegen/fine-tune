# Fine-Tuning a Small Language Model

This project demonstrates how to fine-tune a small language model (DistilGPT-2) using handcrafted training examples, with support for both **full fine-tuning** and **LoRA (Low-Rank Adaptation)**.

## Overview

- **Model**: DistilGPT-2 (82M parameters)
- **Task**: Python programming Q&A
- **Training Examples**: 100 handcrafted question-answer pairs
- **Framework**: Hugging Face Transformers
- **Fine-tuning Methods**:
  - **Full Fine-tuning**: Updates all model parameters
  - **LoRA**: Parameter-efficient fine-tuning (only ~0.3M parameters trained)

## Project Structure

```
fine-tune/
├── README.md                # This file
├── requirements.txt         # Python dependencies
├── training_data.jsonl      # 100 handcrafted training examples
├── train.py                # Full fine-tuning script
├── train_lora.py           # LoRA fine-tuning script
├── inference.py            # Inference script (full fine-tuning)
└── inference_lora.py       # Inference script (LoRA)
```

## Installation

### 1. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- PyTorch
- Transformers (Hugging Face)
- Datasets
- Accelerate
- PEFT (Parameter-Efficient Fine-Tuning for LoRA)
- scikit-learn
- NumPy

## Training Data

The `training_data.jsonl` file contains 100 handcrafted examples covering:

- Python basics (syntax, data types)
- Data structures (lists, dictionaries, sets, tuples)
- Functions and classes
- File I/O
- Exception handling
- Common libraries (os, sys, math, json, etc.)
- Best practices
- Comprehensions and generators
- Decorators and context managers

Each example follows this format:
```json
{
  "prompt": "Question text here",
  "completion": "Detailed answer with code examples"
}
```

## Choosing a Fine-Tuning Method

This project supports two fine-tuning approaches:

### Full Fine-Tuning (`train.py`)

**Pros:**
- Maximum model adaptation to your data
- Potentially better performance on complex tasks
- Simple to understand and use

**Cons:**
- Trains all 82M parameters
- Slower training
- Higher memory usage
- Larger saved model size

**Use when:** You have sufficient compute resources and want maximum performance.

### LoRA Fine-Tuning (`train_lora.py`) - Recommended

**Pros:**
- Trains only ~0.3M parameters (99.6% reduction!)
- 2-3x faster training
- Much lower memory usage
- Can train on CPU more easily
- Smaller saved model (adapters only)
- Can maintain multiple adapters for different tasks

**Cons:**
- Slightly more complex setup
- Requires PEFT library

**Use when:** You want efficient training, have limited resources, or need multiple task adaptations.

## Fine-Tuning the Model

### Option 1: Full Fine-Tuning

```bash
python train.py
```

**What happens:**
1. Loads DistilGPT-2 pre-trained model
2. Loads 100 training examples from `training_data.jsonl`
3. Splits data into train (90%) and validation (10%)
4. Fine-tunes all 82M parameters for 3 epochs
5. Saves the fine-tuned model to `fine-tuned-model/`

### Option 2: LoRA Fine-Tuning (Recommended)

```bash
python train_lora.py
```

**What happens:**
1. Loads DistilGPT-2 pre-trained model
2. Applies LoRA configuration (only ~0.3M trainable parameters)
3. Loads 100 training examples from `training_data.jsonl`
4. Splits data into train (90%) and validation (10%)
5. Fine-tunes only the LoRA adapters for 3 epochs
6. Saves the LoRA adapters to `fine-tuned-model-lora/`

### Training Parameters

**Full Fine-Tuning:**
- **Epochs**: 3
- **Batch size**: 4
- **Learning rate**: 5e-5
- **Trainable parameters**: 82M
- **Max sequence length**: 512 tokens
- **Optimizer**: AdamW with weight decay

**LoRA Fine-Tuning:**
- **Epochs**: 3
- **Batch size**: 4
- **Learning rate**: 1e-4 (higher for LoRA)
- **Trainable parameters**: ~0.3M (99.6% reduction!)
- **LoRA rank**: 8
- **LoRA alpha**: 32
- **Target modules**: attention and projection layers
- **Max sequence length**: 512 tokens
- **Optimizer**: AdamW with weight decay

### Expected Training Time

**Full Fine-Tuning:**
- **CPU**: ~30-60 minutes
- **GPU**: ~5-10 minutes

**LoRA Fine-Tuning:**
- **CPU**: ~10-20 minutes
- **GPU**: ~2-5 minutes

### GPU Support

The script automatically uses GPU if available (CUDA). For faster training:
- Install PyTorch with CUDA support
- The script uses mixed precision (fp16) on GPU

## Using the Fine-Tuned Model

### Full Fine-Tuning Model

**Interactive Mode:**

```bash
python inference.py
```

**Single Question:**

```bash
python inference.py --question "What is a list comprehension?"
```

### LoRA Fine-Tuned Model

**Interactive Mode:**

```bash
python inference_lora.py
```

**Single Question:**

```bash
python inference_lora.py --question "What is a list comprehension?"
```

### Command-Line Options

**For `inference.py`:**
- `--model PATH`: Path to fine-tuned model (default: `fine-tuned-model`)
- `--question TEXT`: Ask single question
- `--max-length N`: Maximum response length (default: 256)
- `--temperature T`: Sampling temperature (default: 0.7)

**For `inference_lora.py`:**
- `--model PATH`: Path to LoRA adapters (default: `fine-tuned-model-lora`)
- `--base-model NAME`: Base model name (default: `distilgpt2`)
- `--question TEXT`: Ask single question
- `--max-length N`: Maximum response length (default: 256)
- `--temperature T`: Sampling temperature (default: 0.7)

## Programmatic Usage

### Full Fine-Tuning Model

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load model
tokenizer = AutoTokenizer.from_pretrained("fine-tuned-model")
model = AutoModelForCausalLM.from_pretrained("fine-tuned-model")

# Generate response
prompt = "Question: How do I read a file in Python?\n\nAnswer:"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_length=200)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(response)
```

### LoRA Fine-Tuned Model

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Load base model
base_model = AutoModelForCausalLM.from_pretrained("distilgpt2")

# Load LoRA adapters
model = PeftModel.from_pretrained(base_model, "fine-tuned-model-lora")
tokenizer = AutoTokenizer.from_pretrained("fine-tuned-model-lora")

# Generate response
prompt = "Question: How do I read a file in Python?\n\nAnswer:"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_length=200)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(response)
```

## Customizing for Your Use Case

### 1. Create Your Own Training Data

Edit `training_data.jsonl` with your own examples:

```json
{"prompt": "Your question", "completion": "Your answer"}
{"prompt": "Another question", "completion": "Another answer"}
```

### 2. Modify Training Parameters

Edit `train.py` to adjust:
- Number of epochs
- Batch size
- Learning rate
- Model size (try `gpt2`, `gpt2-medium`, etc.)

### 3. Change the Task

The current setup is for Q&A, but you can adapt it for:
- Code generation
- Text summarization
- Creative writing
- Any text-to-text task

Just modify the prompt format in the training and inference scripts.

## LoRA Deep Dive

### What is LoRA?

LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning technique that:
- Freezes the pre-trained model weights
- Injects trainable low-rank decomposition matrices into each layer
- Significantly reduces the number of trainable parameters
- Achieves comparable or better performance than full fine-tuning

### LoRA Configuration Parameters

In `train_lora.py`, you can adjust these parameters:

```python
lora_config = LoraConfig(
    r=8,                    # Rank (higher = more parameters, better fit)
    lora_alpha=32,          # Scaling factor (typically 2-4x the rank)
    lora_dropout=0.1,       # Dropout for regularization
    target_modules=["c_attn", "c_proj"],  # Which layers to adapt
)
```

**Parameter Guidelines:**
- **r (rank)**: 4-16 for small models, 16-64 for larger models
- **lora_alpha**: Usually set to 2-4x the rank value
- **lora_dropout**: 0.05-0.1 for regularization
- **target_modules**: Attention layers usually give best results

### Multiple LoRA Adapters

One powerful feature of LoRA is the ability to maintain multiple adapters:

```bash
# Train different adapters for different tasks
python train_lora.py  # Saves to fine-tuned-model-lora/
# Modify training data for a different task
python train_lora.py  # Modify output_dir to save elsewhere
```

Then switch between them during inference:

```bash
python inference_lora.py --model fine-tuned-model-lora-task1
python inference_lora.py --model fine-tuned-model-lora-task2
```

### Merging LoRA Adapters

You can merge LoRA adapters back into the base model for deployment:

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

# Load base model and adapters
base_model = AutoModelForCausalLM.from_pretrained("distilgpt2")
lora_model = PeftModel.from_pretrained(base_model, "fine-tuned-model-lora")

# Merge and save as a standard model
merged_model = lora_model.merge_and_unload()
merged_model.save_pretrained("merged-model")
```

## Model Comparison

### Base Model Options

| Model | Parameters | Speed | Quality |
|-------|------------|-------|---------|
| DistilGPT-2 | 82M | Fast | Good |
| GPT-2 | 124M | Medium | Better |
| GPT-2 Medium | 355M | Slow | Best |

This project uses DistilGPT-2 for speed and resource efficiency.

### Fine-Tuning Method Comparison

| Method | Trainable Params | Training Time | Memory | Model Size | Use Case |
|--------|-----------------|---------------|--------|------------|----------|
| Full Fine-Tuning | 82M (100%) | Slower | High | ~330MB | Maximum performance |
| LoRA | ~0.3M (0.4%) | 2-3x faster | Low | ~1.2MB adapters | Efficient, multiple tasks |

## Tips for Better Results

### General Tips

1. **More Data**: 100 examples is minimal. 1000+ examples will give better results.
2. **Consistent Format**: Keep prompt/completion format consistent.
3. **Quality over Quantity**: Well-written examples are better than many poor ones.
4. **Balanced Topics**: Cover all topics you want the model to handle.
5. **Validation**: Always validate on held-out examples.

### LoRA-Specific Tips

1. **Start with rank=8**: Good balance between performance and efficiency
2. **Increase rank if underfitting**: Try r=16 or r=32 for more complex tasks
3. **Higher learning rate**: LoRA typically works better with 1e-4 vs 5e-5 for full fine-tuning
4. **Train longer**: LoRA can benefit from more epochs without overfitting as easily
5. **Experiment with target modules**: Try different layer combinations for best results

## Troubleshooting

### Out of Memory Error

**For full fine-tuning (`train.py`):**
```python
per_device_train_batch_size=2  # Instead of 4
```

**For LoRA (`train_lora.py`):**
- LoRA should use much less memory, but you can still reduce batch size if needed
- Try reducing the LoRA rank: `r=4` instead of `r=8`

### Model Not Improving

**General:**
- Increase number of epochs
- Check training data quality
- Try different learning rates
- Add more training examples

**For LoRA:**
- Increase LoRA rank (e.g., from r=8 to r=16)
- Increase lora_alpha proportionally
- Try targeting more modules
- Increase learning rate to 2e-4 or 3e-4

### Slow Training

**Options:**
- Use GPU if available
- Switch to LoRA fine-tuning (2-3x faster)
- Reduce max sequence length
- Use smaller model (DistilGPT-2)
- Reduce batch size and enable gradient accumulation

### LoRA Model Loading Issues

If you get errors loading LoRA adapters:
```python
# Make sure to load base model first, then adapters
from transformers import AutoModelForCausalLM
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained("distilgpt2")
model = PeftModel.from_pretrained(base_model, "fine-tuned-model-lora")
```

## Advanced: Quantization and Deployment

### Quantizing Full Fine-Tuned Models

After training, you can quantize the model for faster inference:

```python
from transformers import AutoModelForCausalLM
import torch

model = AutoModelForCausalLM.from_pretrained("fine-tuned-model")

# Dynamic quantization
quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)

# Save
quantized_model.save_pretrained("fine-tuned-model-quantized")
```

### Combining LoRA with Quantization

You can use LoRA with quantized base models for even more efficiency:

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
import torch

# Load model in 8-bit
quantization_config = BitsAndBytesConfig(load_in_8bit=True)
model = AutoModelForCausalLM.from_pretrained(
    "distilgpt2",
    quantization_config=quantization_config,
    device_map="auto"
)

# Apply LoRA
lora_config = LoraConfig(r=8, lora_alpha=32, target_modules=["c_attn", "c_proj"])
model = get_peft_model(model, lora_config)

# Train as usual...
```

## Resources

### Documentation

- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [PEFT Documentation](https://huggingface.co/docs/peft/)
- [Fine-tuning Guide](https://huggingface.co/docs/transformers/training)

### Papers

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [GPT-2 Paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

### Tutorials

- [PEFT LoRA Tutorial](https://huggingface.co/docs/peft/task_guides/clm-prompt-tuning)
- [Parameter-Efficient Fine-Tuning](https://huggingface.co/blog/peft)

## License

This code is provided as-is for educational purposes.

## Next Steps

### Getting Started

1. **Choose your method:**
   - For fastest training and efficiency: `python train_lora.py`
   - For maximum performance: `python train.py`

2. **Test the model:**
   - LoRA model: `python inference_lora.py`
   - Full fine-tuned model: `python inference.py`

### Advanced Experimentation

3. **Experiment with your own training data:**
   - Create custom examples in `training_data.jsonl`
   - Adjust the data format for your task

4. **Try different configurations:**
   - Adjust LoRA rank and alpha in `train_lora.py`
   - Experiment with different learning rates
   - Try longer training (more epochs)

5. **Scale up:**
   - Try larger models (GPT-2, GPT-2 Medium)
   - Train multiple LoRA adapters for different tasks
   - Combine with quantization for deployment

Happy fine-tuning! 🚀
