# Nicolas Sepello

from transformers import AutoTokenizer
from _transformer import Transformer, EmbeddingWithProjection
from tests import *
import torch

# I want the parameters to be around 10 million

# Layer Config
layers = 4
d_model = 256 # hidden dimension
d_embed = 256 # embedding size
attention_heads = 4
ffn_size = 1024
context_length = 64
vocab_size = 5000

# Loading sample data
checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fase=True, use_multiprocessing=False)
sequences = ["I've been waiting for a course my whole life", "So have I!"]

# Will truncate sequences that are longer than model max length
# 512 for bert or distilbert
max_positional_embedding = 512
model_inputs = tokenizer(sequences, truncation=True, padding="longest")

# Check vocab size from the tokenizer
# Happen to be the same as the default
vocab_size = 5000#tokenizer.vocab_size
print(f"Tokenizer vocab size: {vocab_size}")

input_ids = torch.tensor(model_inputs['input_ids'])
embedder = EmbeddingWithProjection(vocab_size=vocab_size, d_embed=d_embed, d_model=d_model)
output = embedder(input_ids)

print(f"Input shape: {input_ids.shape}")
print(f"Embedded shape after projection: {output.shape}")

