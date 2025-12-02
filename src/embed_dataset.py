import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer
import numpy as np
from tqdm import tqdm

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DATA_PATH = Path("data/prompts_raw.jsonl")
OUT_EMB = Path("data/embeddings.npy")
OUT_META = Path("data/meta.jsonl")


def load_model():
    print(f"Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
        output_hidden_states=True,
    )
    model.eval()
    return tokenizer, model


def load_prompts():
    texts = []
    labels = []
    variants = []
    with DATA_PATH.open() as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            texts.append(obj["text"])
            labels.append(obj["label"])
            variants.append(obj.get("variant", "unknown"))
    return texts, labels, variants


def embed_all(tokenizer, model, texts, batch_size=16):
    all_embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch = texts[i : i + batch_size]
        with torch.no_grad():
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt"
            ).to(model.device)
            outputs = model(**inputs)
            last_hidden = outputs.last_hidden_state  # [B, T, d]
            emb = last_hidden.mean(dim=1)           # [B, d]
            all_embs.append(emb.cpu())
    return torch.cat(all_embs, dim=0)


if __name__ == "__main__":
    texts, labels, variants = load_prompts()
    print(f"Loaded {len(texts)} prompts.")

    tokenizer, model = load_model()
    embs = embed_all(tokenizer, model, texts)

    print("Final embeddings:", embs.shape)
    np.save(OUT_EMB, embs.numpy())

    # write meta info (text + label + variant) alongside embeddings
    with OUT_META.open("w") as f:
        for t, lab, var in zip(texts, labels, variants):
            f.write(json.dumps({"text": t, "label": lab, "variant": var}) + "\n")

    print("Saved to:")
    print(" ", OUT_EMB)
    print(" ", OUT_META)
