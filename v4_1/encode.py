"""Rebuild the frozen public features with a local stock encoder, one prompt at a time."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .voices import VECTORS, digest, examples, prompts


def encode(model_path, texts):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    model = AutoModel.from_pretrained(model_path, local_files_only=True, dtype="auto", use_safetensors=True).eval()
    with torch.inference_mode():
        for i, text in enumerate(texts):
            batch = tok(text, return_tensors="pt")
            if batch.input_ids.shape[1] > 128:
                raise ValueError(f"example {i} exceeds deployment token budget")
            state = model(**batch, use_cache=False).last_hidden_state[0, -1, :128].float()
            yield torch.nn.functional.normalize(state, dim=0).numpy()
            if (i + 1) % 100 == 0:
                print(f"encoded {i + 1}/{len(texts)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    texts = prompts(examples())
    features = np.stack(list(encode(parser.parse_args().model, texts)))
    np.savez_compressed(VECTORS, x=features, digest=digest(texts))
