#!/usr/bin/env python3
"""
Fine-tune a small language model (DistilGPT-2) on custom training data.

This script:
1. Loads handcrafted training examples from JSONL file
2. Fine-tunes DistilGPT-2 (82M parameters)
3. Saves the fine-tuned model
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


def main():
    print("=" * 60)
    print("Fine-tuning Language Model")
    print("=" * 60)

    # Configuration
    model_name = "distilgpt2"  # Small, fast model (82M parameters)
    training_data_path = "training_data.jsonl"
    output_dir = "fine-tuned-model"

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
        learning_rate=5e-5,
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

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"\nModel saved to: {output_dir}")
    print("\nTo use the model:")
    print(f"  from transformers import AutoTokenizer, AutoModelForCausalLM")
    print(f"  tokenizer = AutoTokenizer.from_pretrained('{output_dir}')")
    print(f"  model = AutoModelForCausalLM.from_pretrained('{output_dir}')")

    # Display final metrics
    print("\nFinal Evaluation:")
    metrics = trainer.evaluate()
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
