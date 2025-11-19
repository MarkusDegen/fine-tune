#!/usr/bin/env python3
"""
Fine-tune a small language model (DistilGPT-2) using LoRA (Low-Rank Adaptation).

LoRA is a parameter-efficient fine-tuning method that:
- Only trains a small number of additional parameters (adapters)
- Requires significantly less memory and compute
- Can achieve comparable results to full fine-tuning
- Allows easy switching between different adaptations

This script:
1. Loads handcrafted training examples from JSONL file
2. Applies LoRA to DistilGPT-2 (82M parameters)
3. Fine-tunes only the LoRA adapters (~0.3M trainable parameters)
4. Saves the LoRA adapters
"""

import json
import torch
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
from sklearn.model_selection import train_test_split


def load_training_data(file_path):
    """Load training data from JSONL file."""
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            item = json.loads(line)
            # Format as instruction-following conversation
            text = f"Question: {item['prompt']}\n\nAnswer: {item['completion']}"
            data.append({'text': text})
    return data


def prepare_dataset(data, tokenizer, test_size=0.1):
    """Prepare dataset for training."""
    # Split into train/validation
    train_data, val_data = train_test_split(data, test_size=test_size, random_state=42)

    # Create datasets
    train_dataset = Dataset.from_list(train_data)
    val_dataset = Dataset.from_list(val_data)

    # Tokenize
    def tokenize_function(examples):
        return tokenizer(
            examples['text'],
            truncation=True,
            max_length=512,
            padding='max_length'
        )

    train_dataset = train_dataset.map(tokenize_function, batched=True, remove_columns=['text'])
    val_dataset = val_dataset.map(tokenize_function, batched=True, remove_columns=['text'])

    return train_dataset, val_dataset


def print_trainable_parameters(model):
    """Print the number of trainable parameters in the model."""
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    print(f"Trainable params: {trainable_params:,} || "
          f"All params: {all_param:,} || "
          f"Trainable%: {100 * trainable_params / all_param:.2f}%")


def main():
    print("=" * 60)
    print("Fine-tuning Language Model with LoRA")
    print("=" * 60)

    # Configuration
    model_name = "distilgpt2"  # Small, fast model (82M parameters)
    training_data_path = "training_data.jsonl"
    output_dir = "fine-tuned-model-lora"

    # Check CUDA availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load tokenizer and model
    print(f"\nLoading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    # Set pad token (GPT-2 doesn't have one by default)
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = model.config.eos_token_id

    # Configure LoRA
    print("\nConfiguring LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,  # Rank of the low-rank matrices
        lora_alpha=32,  # Scaling factor
        lora_dropout=0.1,  # Dropout probability
        target_modules=["c_attn", "c_proj"],  # Modules to apply LoRA to
        bias="none",  # Don't train bias parameters
    )

    # Apply LoRA to the model
    model = get_peft_model(model, lora_config)
    print("\nLoRA configuration applied!")
    print_trainable_parameters(model)

    # Load and prepare data
    print(f"\nLoading training data from: {training_data_path}")
    data = load_training_data(training_data_path)
    print(f"Loaded {len(data)} training examples")

    print("\nPreparing dataset...")
    train_dataset, val_dataset = prepare_dataset(data, tokenizer)
    print(f"Train set size: {len(train_dataset)}")
    print(f"Validation set size: {len(val_dataset)}")

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # Causal language modeling
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir=f"{output_dir}/logs",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_steps=100,
        save_total_limit=2,
        learning_rate=1e-4,  # Higher learning rate for LoRA
        fp16=device == "cuda",  # Use mixed precision on GPU
        report_to="none",  # Disable wandb/tensorboard
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
    )

    # Initialize trainer
    print("\nInitializing trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    # Train
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60 + "\n")

    trainer.train()

    # Save final model
    print("\n" + "=" * 60)
    print("Training complete! Saving model...")
    print("=" * 60)

    # Save LoRA adapters
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"\nLoRA adapters saved to: {output_dir}")
    print("\nTo use the model:")
    print(f"  from transformers import AutoTokenizer, AutoModelForCausalLM")
    print(f"  from peft import PeftModel")
    print(f"  ")
    print(f"  base_model = AutoModelForCausalLM.from_pretrained('{model_name}')")
    print(f"  model = PeftModel.from_pretrained(base_model, '{output_dir}')")
    print(f"  tokenizer = AutoTokenizer.from_pretrained('{output_dir}')")

    # Display final metrics
    print("\nFinal Evaluation:")
    metrics = trainer.evaluate()
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    # Print model size comparison
    print("\n" + "=" * 60)
    print("LoRA Advantages:")
    print("=" * 60)
    print("✓ Only ~0.3M parameters trained (vs 82M for full fine-tuning)")
    print("✓ Much faster training and less memory usage")
    print("✓ Can train multiple adapters for different tasks")
    print("✓ Easy to merge adapters back into base model")
    print("=" * 60)


if __name__ == "__main__":
    main()
