# Fine-Tuning a Small Language Model

This project demonstrates how to fine-tune a small language model (DistilGPT-2) using handcrafted training examples.

## Overview

- **Model**: DistilGPT-2 (82M parameters)
- **Task**: Python programming Q&A
- **Training Examples**: 100 handcrafted question-answer pairs
- **Framework**: Hugging Face Transformers

## Project Structure

```
fine-tune/
├── README.md                # This file
├── requirements.txt         # Python dependencies
├── training_data.jsonl      # 100 handcrafted training examples
├── train.py                # Fine-tuning script
└── inference.py            # Inference/evaluation script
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

## Fine-Tuning the Model

### Basic Usage

```bash
python train.py
```

### What Happens During Training

1. Loads DistilGPT-2 pre-trained model
2. Loads 100 training examples from `training_data.jsonl`
3. Splits data into train (90%) and validation (10%)
4. Fine-tunes for 3 epochs
5. Saves the fine-tuned model to `fine-tuned-model/`

### Training Parameters

- **Epochs**: 3
- **Batch size**: 4
- **Learning rate**: 5e-5
- **Max sequence length**: 512 tokens
- **Optimizer**: AdamW with weight decay

### Expected Training Time

- **CPU**: ~30-60 minutes
- **GPU**: ~5-10 minutes

### GPU Support

The script automatically uses GPU if available (CUDA). For faster training:
- Install PyTorch with CUDA support
- The script uses mixed precision (fp16) on GPU

## Using the Fine-Tuned Model

### Interactive Mode

Ask questions interactively:

```bash
python inference.py
```

Example session:
```
Your question: How do I create a dictionary in Python?

ANSWER:
You can create a dictionary using curly braces {} with key-value pairs:

my_dict = {'name': 'Alice', 'age': 30, 'city': 'NYC'}

Or using the dict() constructor:

my_dict = dict(name='Alice', age=30, city='NYC')
```

### Single Question Mode

Ask a single question:

```bash
python inference.py --question "What is a list comprehension?"
```

### Command-Line Options

```bash
python inference.py --help
```

Options:
- `--model PATH`: Path to fine-tuned model (default: `fine-tuned-model`)
- `--question TEXT`: Ask single question
- `--max-length N`: Maximum response length (default: 256)
- `--temperature T`: Sampling temperature (default: 0.7)

## Programmatic Usage

You can also use the model in your own Python code:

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

Just modify the prompt format in `train.py` and `inference.py`.

## Model Comparison

| Model | Parameters | Speed | Quality |
|-------|------------|-------|---------|
| DistilGPT-2 | 82M | Fast | Good |
| GPT-2 | 124M | Medium | Better |
| GPT-2 Medium | 355M | Slow | Best |

This project uses DistilGPT-2 for speed and resource efficiency.

## Tips for Better Results

1. **More Data**: 100 examples is minimal. 1000+ examples will give better results.
2. **Consistent Format**: Keep prompt/completion format consistent.
3. **Quality over Quantity**: Well-written examples are better than many poor ones.
4. **Balanced Topics**: Cover all topics you want the model to handle.
5. **Validation**: Always validate on held-out examples.

## Troubleshooting

### Out of Memory Error

Reduce batch size in `train.py`:
```python
per_device_train_batch_size=2  # Instead of 4
```

### Model Not Improving

- Increase number of epochs
- Check training data quality
- Try different learning rates
- Add more training examples

### Slow Training

- Use GPU if available
- Reduce max sequence length
- Use smaller model (DistilGPT-2)

## Advanced: Quantization and Deployment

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

## Resources

- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Fine-tuning Guide](https://huggingface.co/docs/transformers/training)
- [GPT-2 Paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

## License

This code is provided as-is for educational purposes.

## Next Steps

1. Run the training: `python train.py`
2. Test the model: `python inference.py`
3. Experiment with your own training data
4. Try different models and hyperparameters
5. Deploy your fine-tuned model

Happy fine-tuning!
