"""Claim parsing and pooled text encoding shared by training and retrieval."""

import os
import re
from time import perf_counter
import numpy as np
from patent_novelty.features.claims import CANCELLED, CLAIM_MARKER
from patent_novelty.features.embeddings import MODEL, REVISION

DEPENDENCY = re.compile(r"\b(?:claims?|cl\.)\s+(?:nos?\.\s*)?\d|\b(?:preceding|previous|foregoing) claims?\b", re.I)


def first_independent_claim(text):
    if not isinstance(text, str):
        return None
    text = text.strip()
    markers = list(CLAIM_MARKER.finditer(text))
    if not markers or markers[0].start() != 0:
        return None
    expected = 1
    for index, marker in enumerate(markers):
        number, last = int(marker[1]), int(marker[2] or marker[1])
        if number != expected or last < number:
            return None
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        body = text[marker.end():end].strip()
        expected = last + 1
        if CANCELLED.fullmatch(body):
            continue
        if last != number or not any(char.isalpha() for char in body):
            return None
        if not DEPENDENCY.search(body):
            return body
    return None


def load_encoder(device):
    import torch
    from transformers import AutoModel, AutoTokenizer
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    local = os.environ.get("PATENT_MODEL_DIR")
    source = local or MODEL
    options = {"local_files_only": True} if local else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModel.from_pretrained(source, dtype=dtype, **options).to(device).eval()
    return tokenizer, model


def joint_text(sample, tokenizer):
    separator = f" {tokenizer.sep_token} "
    text = sample.title.fillna("").str.cat(sample.abstract.fillna(""), sep=separator)
    return text.str.cat(sample.claims, sep=separator)


def encode(texts, device, batch_size, window, tokenizer, model):
    import torch
    if window > tokenizer.model_max_length:
        raise ValueError("Requested window exceeds the model's supported input length")
    capacity = window - tokenizer.num_special_tokens_to_add(pair=False)
    tokens = tokenizer(list(texts), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    limits = [(len(row) + capacity - 1) // capacity for row in tokens]
    chunks = [
        (i, [tokenizer.cls_token_id, *row[offset:offset + capacity], tokenizer.sep_token_id])
        for i, row in enumerate(tokens)
        for offset in range(0, len(row), capacity)
    ]
    chunks.sort(key=lambda chunk: len(chunk[1]))
    print(f"Encoding {len(chunks):,} chunks from {len(texts):,} patents, "
          f"median {np.median(limits):.0f} chunks per patent", flush=True)
    partial_sums = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    started = perf_counter()
    reported = started
    with torch.inference_mode():
        for offset in range(0, len(chunks), batch_size):
            batch = chunks[offset:offset + batch_size]
            inputs = tokenizer.pad({"input_ids": [row for _, row in batch]}, return_tensors="pt").to(device)
            cls = model(**inputs).last_hidden_state[:, 0].float()
            vectors = torch.nn.functional.normalize(cls).cpu().numpy()
            np.add.at(partial_sums, [index for index, _ in batch], vectors)
            completed = offset + len(batch)
            now = perf_counter()
            if now - reported >= 10 or completed == len(chunks):
                print(f"Encoded {completed:,} / {len(chunks):,} chunks "
                      f"({completed / (now - started):.1f} chunks/s)", flush=True)
                reported = now
    norms = np.linalg.norm(partial_sums, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Invalid pooled embedding")
    return partial_sums / norms, limits
