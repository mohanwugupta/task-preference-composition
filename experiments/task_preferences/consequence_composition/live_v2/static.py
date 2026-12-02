"""Context-independent word vectors from the pinned MPNet input token table."""

from pathlib import Path
import re, os
import numpy as np
from ..common import read, freeze, digest


def build(data, root, repository):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from feature_space_pilot.utility_validation.embedding_pca.embeddings import (
        model_files,
    )

    config = read(Path(repository) / "configs/utility_feature_embedding_pca.json")
    config["output_root"] = str(Path(repository) / config["output_root"])
    folder, hashes = model_files(config, "mpnet", allow_download=False)
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    model = SentenceTransformer(
        str(folder.resolve()),
        device="cpu",
        local_files_only=True,
        trust_remote_code=False,
        token=False,
    )
    model.eval()
    tokenizer = model.tokenizer
    table = model[0].auto_model.get_input_embeddings().weight.detach().cpu().numpy()
    words = [
        re.findall(r"\w+|[^\w\s]", r["text"], flags=re.UNICODE) for r in data["tasks"]
    ]
    vocabulary = sorted({w for row in words for w in row})
    vectors = {}
    unknown = {}
    for word in vocabulary:
        ids = tokenizer.encode(word, add_special_tokens=False)
        if not ids:
            raise ValueError("Empty native word encoding")
        vectors[word] = np.mean(table[ids], axis=0)
        unknown[word] = ids.count(tokenizer.unk_token_id)
    sums = []
    means = []
    for row in words:
        v = np.array([vectors[w] for w in row])
        sums.append(v.sum(axis=0))
        means.append(v.mean(axis=0))
    np.save(root / "static_sum.npy", np.asarray(sums, np.float32), allow_pickle=False)
    np.save(root / "static_mean.npy", np.asarray(means, np.float32), allow_pickle=False)
    np.save(
        root / "word_vectors.npy",
        np.asarray([vectors[w] for w in vocabulary], np.float32),
        allow_pickle=False,
    )
    freeze(
        root / "STATIC_MANIFEST.json",
        dict(
            model=config["models"]["mpnet"],
            model_files=hashes,
            source_ids=[r["id"] for r in data["tasks"]],
            text_sha256=[digest(r["text"]) for r in data["tasks"]],
            vocabulary=vocabulary,
            tokenizer="Unicode words plus every non-whitespace punctuation character; native MPNet wordpieces per isolated word; no stop-word or negation removal",
            layer="Input word embedding table only, no positional embeddings and no contextual transformer states",
            wordpiece_aggregation="Arithmetic mean of native input-token vectors per isolated word, fixed across contexts",
            pooling="Unnormalized word-vector sum and mean, same training-only ridge procedure",
            OOV_policy="Native unknown-token vector, never silent deletion",
            unknown_wordpieces_by_word={w: n for w, n in unknown.items() if n},
            word_counts=[len(row) for row in words],
            limitations="Shares pretraining/vocabulary with contextual MPNet; not independent GloVe/word2vec robustness.",
            api_calls=0,
        ),
    )
