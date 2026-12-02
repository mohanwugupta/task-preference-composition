"""Target-blind lexical and pinned local MPNet caches; never hosted generation."""

import os, re, importlib.metadata
from pathlib import Path
import numpy as np
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import CountVectorizer
from .common import freeze, sha, read, digest


def lexical_design(texts, train):
    if not train or len(set(train)) != len(train):
        raise ValueError("Explicit unique training rows required")
    vectorizer = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
    vectorizer.fit([texts[i] for i in train])
    counts = vectorizer.transform(texts).astype(float)
    total = np.asarray(counts.sum(axis=1)).ravel()
    relative = counts.multiply(1 / np.maximum(total, 1)[:, None]).tocsr()
    return (
        counts,
        relative,
        dict(
            vocabulary=vectorizer.vocabulary_,
            training_rows=train,
            tokenizer="Unicode word regex, lowercase, no stop words; negation retained",
            package=importlib.metadata.version("scikit-learn"),
            instruction="Refit vocabulary/TF-IDF/scaling on each inner-training fold; this final-B cache must not be used as an inner-fold training transform.",
        ),
    )


def pool_rows(vectors, owner, n_items):
    vectors = np.asarray(vectors, float)
    owner = np.asarray(owner, int)
    counts = np.bincount(owner, minlength=n_items)
    if len(vectors) != len(owner) or np.any(counts == 0):
        raise ValueError("Missing feature rows; never fill to fixed count")
    sums = np.zeros((n_items, vectors.shape[1]))
    np.add.at(sums, owner, vectors)
    return sums, sums / counts[:, None], counts


def build(data, root, repository, mpnet=True):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    tasks = data["tasks"]
    texts = [t["text"] for t in tasks]
    ids = [t["id"] for t in tasks]
    train = [i for i, t in enumerate(tasks) if t["n_features"] <= 1]
    counts, freq, lex = lexical_design(texts, train)
    save_npz(root / "lexical_counts.npz", counts)
    save_npz(root / "lexical_relative.npz", freq)
    freeze(
        root / "lexical.json",
        dict(
            lex,
            training_ids=[ids[i] for i in train],
            source_ids=ids,
            source_text_sha256=[digest(s) for s in texts],
        ),
    )
    numeric = np.array(
        [[t["characters"], t["words"], t["n_features"]] for t in tasks], float
    )
    np.save(root / "length_count.npy", numeric, allow_pickle=False)
    registry = dict(
        lexical="available_final_B_vocabulary; refit inside each inner fold",
        length="available",
        experimental_indicators="available from named factors; interaction columns are zero on B and not identifiable",
        static_word_vectors="pending reproducible model/license/OOV selection; not silently substituted",
        semantic_C8x2="not generated: hosted calls unapproved",
        semantic_variable24="not generated: hosted calls unapproved",
        feature_row_PCA="reuse historical Cache/final_predict after valid feature rows exist; training rows only",
        nonlinear_interactions="secondary composition-trained arm only; not estimable from B singleton labels alone",
        mpnet="not requested",
    )
    if mpnet:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from feature_space_pilot.utility_validation.embedding_pca.embeddings import (
            model_files,
            validate_vectors,
        )

        config = read(Path(repository) / "configs/utility_feature_embedding_pca.json")
        config["output_root"] = str(Path(repository) / config["output_root"])
        folder, model_hashes = model_files(config, "mpnet", allow_download=False)
        import torch, sys

        overlay = Path(repository) / config["dependency_overlay"]
        if overlay.exists():
            sys.path.insert(0, str(overlay))
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.use_deterministic_algorithms(True)
        model = SentenceTransformer(
            str(folder.resolve()),
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
            token=False,
        )
        model.eval()
        model.default_prompt_name = None
        sentences = []
        sums = []
        means = []
        token_rows = []
        all_special = set(model.tokenizer.all_special_ids)
        with torch.inference_mode():
            for start in range(0, len(texts), 16):
                batch_text = texts[start : start + 16]
                raw = model.tokenizer(batch_text, padding=False, truncation=False)[
                    "input_ids"
                ]
                if any(len(row) > model.max_seq_length for row in raw):
                    raise ValueError(
                        "Task would truncate in pinned MPNet; flag and review inference policy"
                    )
                features = model.tokenize(batch_text)
                output = model(features)
                tokens = output["token_embeddings"]
                mask = features["attention_mask"].bool()
                for special in all_special:
                    mask &= features["input_ids"] != special
                for k, text in enumerate(batch_text):
                    hidden = tokens[k][mask[k]]
                    n = len(hidden)
                    if n == 0:
                        raise ValueError("No content tokens")
                    sums.append(hidden.sum(dim=0).cpu().numpy())
                    means.append(hidden.mean(dim=0).cpu().numpy())
                    token_rows.append(
                        dict(
                            stimulus_id=ids[start + k],
                            text_sha256=digest(text),
                            input_ids=raw[k],
                            content_tokens=n,
                            unknown_tokens=raw[k].count(model.tokenizer.unk_token_id),
                            source_cache="Reproduce last-layer token vectors from exact pinned model files, exact text/input IDs, attention mask and all-special-ID exclusion; no post-pooling normalization.",
                        )
                    )
                sentence = (
                    torch.nn.functional.normalize(
                        output["sentence_embedding"], p=2, dim=1
                    )
                    .cpu()
                    .numpy()
                )
                sentences.extend(sentence)
                if start % 256 == 0:
                    print("Local MPNet rows", min(start + 16, len(texts)), flush=True)
        sentences = np.asarray(sentences, np.float32)
        validate_vectors(sentences, len(texts), 768)
        for name, array in [
            ("whole_task", sentences),
            ("contextual_sum", sums),
            ("contextual_mean", means),
        ]:
            np.save(
                root / (name + ".npy"),
                np.asarray(array, np.float32),
                allow_pickle=False,
            )
        with (root / "token_cache_references.jsonl").open("x") as f:
            from .common import canonical

            for row in token_rows:
                f.write(canonical(row) + "\n")
        freeze(
            root / "mpnet.json",
            dict(
                model=config["models"]["mpnet"],
                files=model_hashes,
                source_ids=ids,
                source_text_sha256=[digest(s) for s in texts],
                layer="last transformer token hidden states; native wordpieces, no word aggregation",
                token_masks="attention mask minus all special IDs",
                whole_task_normalized=True,
                pooled_sum_mean_normalized=False,
                token_counts=[r["content_tokens"] for r in token_rows],
                api_calls=0,
                downloads=False,
                license="Apache-2.0 per pinned model card",
                reuse="Repository model_files/validate_vectors and pinned local model; C8x2 and PCA lineage retained.",
            ),
        )
        registry["mpnet"] = (
            "whole-task and unnormalized contextual-token sum/mean available, source-pinned and target-blind"
        )
    freeze(root / "MODEL_REGISTRY.json", registry)
    freeze(
        root / "CACHE_SEAL.json",
        dict(
            scope="target_blind_representations_no_preference_labels",
            files={p.name: sha(p) for p in sorted(root.iterdir()) if p.is_file()},
            api_calls=0,
        ),
    )
    return registry
