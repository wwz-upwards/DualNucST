"""Training-only expression reference bank and stable cosine retrieval."""
import numpy as np
import torch
from torch.nn import functional as F


def build_reference_keys(anchor, training_expression, device):
    """Embed ordered training expression rows using the fitted expression anchor."""
    values = np.asarray(training_expression, dtype=np.float32)
    if values.ndim != 2 or not values.size:
        raise ValueError("Training expression must be a nonempty matrix")
    keys = []
    with torch.inference_mode():
        for batch in np.array_split(values, range(512, len(values), 512)):
            embeddings = anchor(torch.from_numpy(batch).to(device))
            keys.append(F.normalize(embeddings, dim=-1).cpu().numpy())
    return np.concatenate(keys, axis=0).astype(np.float32)


def retrieve_expression(queries, keys, training_expression, k=400, temperature=0.10):
    """Retrieve expression from training spots using normalized embeddings."""
    if k < 1 or temperature <= 0 or len(keys) != len(training_expression) or not len(keys):
        raise ValueError("Invalid reference bank or retrieval parameters")
    k = min(k, len(keys))
    output = []
    for start in range(0, len(queries), 64):
        similarities = queries[start:start+64] @ keys.T
        indices = np.argsort(-similarities, axis=1, kind="stable")[:, :k]
        logits = np.take_along_axis(similarities, indices, axis=1) / temperature
        logits -= logits.max(1, keepdims=True)
        weights = np.exp(logits)
        weights /= weights.sum(1, keepdims=True)
        output.append(np.einsum("bk,bkg->bg", weights, training_expression[indices], optimize=True))
    return np.concatenate(output, axis=0).astype(np.float32)
