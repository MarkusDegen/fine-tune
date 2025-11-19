#!/usr/bin/env python3
"""
Inference script for the LoRA fine-tuned language model.

This script loads the base model and LoRA adapters, allowing you to:
1. Ask questions interactively
2. Generate responses to custom prompts
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import argparse


def load_model(model_path, base_model_name="distilgpt2"):
    """Load the base model with LoRA adapters."""
    print(f"Loading base model: {base_model_name}")
    print(f"Loading LoRA adapters from: {model_path}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(base_model_name)

    # Load LoRA adapters
    model = PeftModel.from_pretrained(base_model, model_path)

    # Merge adapters into base model for faster inference (optional)
    # model = model.merge_and_unload()

    # Move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Model loaded on: {device}\n")

    return tokenizer, model, device


def generate_response(prompt, tokenizer, model, device, max_length=256, temperature=0.7):
    """Generate a response to the given prompt."""
    # Format prompt to match training format
    formatted_prompt = f"Question: {prompt}\n\nAnswer:"

    # Tokenize
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_length=max_length,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            top_k=50,
            pad_token_id=tokenizer.eos_token_id,
            no_repeat_ngram_size=3,
        )

    # Decode
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract just the answer part
    if "Answer:" in response:
        answer = response.split("Answer:", 1)[1].strip()
    else:
        answer = response

    return answer


def interactive_mode(tokenizer, model, device):
    """Run interactive question-answering mode."""
    print("=" * 60)
    print("Interactive Mode - Ask Python programming questions!")
    print("(Using LoRA fine-tuned model)")
    print("Type 'quit' or 'exit' to stop")
    print("=" * 60 + "\n")

    while True:
        try:
            prompt = input("Your question: ")

            if prompt.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break

            if not prompt.strip():
                continue

            print("\nGenerating response...\n")
            response = generate_response(prompt, tokenizer, model, device)

            print("=" * 60)
            print("ANSWER:")
            print("=" * 60)
            print(response)
            print("=" * 60 + "\n")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")


def single_question_mode(question, tokenizer, model, device):
    """Answer a single question and exit."""
    print(f"Question: {question}\n")
    response = generate_response(question, tokenizer, model, device)
    print("=" * 60)
    print("ANSWER:")
    print("=" * 60)
    print(response)
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Inference with LoRA fine-tuned language model")
    parser.add_argument(
        "--model",
        type=str,
        default="fine-tuned-model-lora",
        help="Path to the LoRA adapter directory"
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="distilgpt2",
        help="Base model name or path"
    )
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Ask a single question (non-interactive mode)"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
        help="Maximum length of generated response"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (higher = more random)"
    )

    args = parser.parse_args()

    # Load model
    tokenizer, model, device = load_model(args.model, args.base_model)

    # Run appropriate mode
    if args.question:
        single_question_mode(args.question, tokenizer, model, device)
    else:
        interactive_mode(tokenizer, model, device)


if __name__ == "__main__":
    main()
