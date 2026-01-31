# Transformer & BERT Implementation

This project explores two key Transformer-based architectures:
1. **Transformer from Scratch**: A complete PyTorch implementation of the original "Attention Is All You Need" architecture for English-to-Italian translation using the OpusBooks dataset.
2. **BERT with LoRA**: Fine-tuning a pre-trained BERT (TinyBERT) model for text classification, leveraging **Low-Rank Adaptation (LoRA)** for parameter-efficient training.

## Features Application
- **Custom Transformer**:
  - Multi-Head Attention components.
  - Encoder-Decoder blocks.
  - Positional Encodings.
  - Label Smoothing and Beam Search decoding (Greedy in basic implementation).
- **BERT & PEFT**:
  - Integration with HuggingFace `transformers` and `peft`.
  - Comparison of full fine-tuning vs. LoRA.
  - Custom Dataset wrappers for PyTorch.

## Requirements
- `torch`
- `transformers`
- `datasets`
- `tokenizers`
- `peft`
- `pandas`, `numpy`, `tqdm`
