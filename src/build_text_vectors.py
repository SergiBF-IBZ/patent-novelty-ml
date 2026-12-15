"""Issue #7: build row-aligned text representations for cosine comparisons."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
FIELDS = {"A61K", "G06F", "H01L"}
ID_COLUMNS = ["application_number", "filing_date", "field"]
MODEL = "AI-Growth-Lab/PatentSBERTa"
REVISION = "3ff1d553c861d8f5bfd902333d97fc95eb6b4c8f"
SEED = 0


def load_corpus(data: Path, limit: int | None) -> pd.DataFrame:
    metadata = pd.read_feather(
        data / "raw/hupd_metadata_2022-02-22.feather",
        columns=["application_number", "filing_date", "main_ipcr_label"],
    )
    metadata["field"] = metadata["main_ipcr_label"].str[:4]
    in_scope = metadata["field"].isin(FIELDS) & metadata["filing_date"].between(
        "2004-01-01", "2017-01-01", inclusive="left"
    )
    metadata = metadata.loc[in_scope, ID_COLUMNS].copy()
    metadata["application_number"] = metadata["application_number"].astype(str).str.zfill(8)

    frames = []
    for year in range(2004, 2017):
        path = data / "text" / f"text_{year}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Copy the yearly text from the team drive.")
        frames.append(pd.read_parquet(path, columns=["application_number", "title", "abstract"]))
    text = pd.concat(frames, ignore_index=True)
    text["application_number"] = text["application_number"].astype(str).str.zfill(8)
    corpus = metadata.merge(text, on="application_number", validate="one_to_one")
    if len(corpus) != len(text):
        raise ValueError("Some text rows have no filing date or field in the project metadata")
    print(f"Matched {len(corpus):,} text rows from 2004–2016", flush=True)
    if limit is not None:
        corpus = corpus.sample(n=limit, random_state=SEED)
    corpus = corpus.sort_values(["filing_date", "application_number"]).reset_index(drop=True)
    corpus["text"] = (
        corpus.pop("title").fillna("").str.cat(corpus.pop("abstract").fillna(""), sep=" ")
    ).str.strip()
    return corpus


def save_ids(corpus: pd.DataFrame, output: Path, stem: str) -> None:
    corpus[ID_COLUMNS].to_parquet(output / f"{stem}_ids.parquet", index=False)


def build_tfidf(data: Path, corpus: pd.DataFrame, output: Path, components: int) -> None:
    apps = pd.read_parquet(
        data / "processed/applications.parquet", columns=["application_number", "block", "split"]
    )
    train = apps.loc[apps["split"].eq("train")]
    for block in ("pre", "post"):
        started = perf_counter()
        train_ids = train.loc[train["block"].eq(block), "application_number"].astype(str).str.zfill(8)
        fit_text = corpus.loc[corpus["application_number"].isin(train_ids), "text"]
        fit_text = fit_text[fit_text.ne("")]
        if len(fit_text) < 2:
            raise ValueError(f"Insufficient training documents for the {block}-AIA vocabulary")
        vectorizer = TfidfVectorizer(
            min_df=2, max_features=50_000, sublinear_tf=True, dtype=np.float32
        )
        # Vocabulary, IDF and SVD directions all come from this block's training set.
        train_matrix = vectorizer.fit_transform(fit_text)
        dimensions = min(components, *train_matrix.shape)
        reducer = TruncatedSVD(n_components=dimensions, random_state=SEED, n_iter=5)
        with threadpool_limits(limits=4, user_api="blas"):
            reducer.fit(train_matrix)
            matrix = vectorizer.transform(corpus["text"])
            reduced = normalize(reducer.transform(matrix), copy=False)
        tfidf, svd = f"tfidf_{block}", f"tfidf_svd_{block}"
        save_npz(output / f"{tfidf}.npz", matrix)
        np.save(output / f"{svd}.npy", reduced)
        save_ids(corpus, output, tfidf)
        save_ids(corpus, output, svd)
        print(
            f"{block}-AIA: {len(fit_text):,} training documents, "
            f"TF-IDF {matrix.shape}, SVD {reduced.shape}, "
            f"{reducer.explained_variance_ratio_.sum():.1%} variance retained, "
            f"{perf_counter() - started:.1f}s",
            flush=True,
        )


def build_patentsberta(
    corpus: pd.DataFrame, output: Path, device_name: str, batch_size: int,
    model_dir: Path | None = None, id_columns: list[str] | None = None,
) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    device = torch.device(device_name)
    dtype = torch.float16 if device.type != "cpu" else torch.float32
    model_source = str(model_dir) if model_dir else MODEL
    model_options = {"local_files_only": True} if model_dir else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(model_source, **model_options)
    model = AutoModel.from_pretrained(model_source, dtype=dtype, **model_options).to(device).eval()
    shape = (len(corpus), model.config.hidden_size)
    partial = output / "patentsberta_partial.npy"
    checkpoint = output / "checkpoint.json"
    id_columns = ID_COLUMNS if id_columns is None else id_columns
    corpus_hashes = pd.util.hash_pandas_object(corpus[[*id_columns, "text"]], index=False)
    corpus_hash = hashlib.sha256(corpus_hashes.to_numpy().tobytes()).hexdigest()
    identity = {"revision": REVISION, "corpus": corpus_hash, "dtype": str(dtype)}
    start_row = 0
    if checkpoint.is_file():
        saved = json.loads(checkpoint.read_text())
        if saved["identity"] != identity:
            raise ValueError("The checkpoint belongs to a different corpus, model, or precision")
        start_row = saved["completed"]
        vectors = np.lib.format.open_memmap(partial, mode="r+")
        if vectors.shape != shape or vectors.dtype != np.float32 or not 0 <= start_row <= len(corpus):
            raise ValueError("Invalid PatentSBERTa checkpoint")
    else:
        vectors = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=shape)

    started = perf_counter()
    last_checkpoint = started
    print(f"Encoded {start_row:,} / {len(corpus):,}", flush=True)
    with torch.inference_mode():
        for offset in range(start_row, len(corpus), batch_size):
            batch = corpus["text"].iloc[offset:offset + batch_size]
            inputs = tokenizer(batch.tolist(), padding=True, truncation=True, max_length=256,
                               return_tensors="pt").to(device)
            # PatentSBERTa's published sentence-transformers configuration uses CLS pooling.
            cls = model(**inputs).last_hidden_state[:, 0].float()
            unit = torch.nn.functional.normalize(cls).cpu().numpy()
            if not np.isfinite(unit).all():
                raise ValueError(f"PatentSBERTa returned non-finite values near row {offset}")
            unit[batch.eq("").to_numpy()] = 0
            completed = offset + len(batch)
            vectors[offset:completed] = unit
            now = perf_counter()
            if now - last_checkpoint >= 10 or completed == len(corpus):
                vectors.flush()
                staged = checkpoint.with_suffix(".tmp")
                staged.write_text(json.dumps({"identity": identity, "completed": completed}))
                staged.replace(checkpoint)
                print(f"Encoded {completed:,} / {len(corpus):,}", flush=True)
                last_checkpoint = now
    corpus[id_columns].to_parquet(output / "patentsberta_ids.parquet", index=False)
    elapsed = perf_counter() - started
    print(f"PatentSBERTa on {device}: {shape} in {elapsed:.1f}s "
          f"({(len(corpus) - start_row) / elapsed:.1f} texts/s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("tfidf", "patentsberta"), required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, help="number of documents in a deterministic pilot")
    parser.add_argument("--components", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if min(args.components, args.batch_size, args.limit or 1) < 1 or args.limit == 0:
        parser.error("components, batch size, and the pilot limit must be positive")

    output = args.output or args.data / "vectors"
    if args.limit is not None and args.output is None:
        output = output / f"pilot_{args.limit}"
    output.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus(args.data, args.limit)
    if args.method == "tfidf":
        with TemporaryDirectory(dir=output) as temporary:
            staging = Path(temporary)
            build_tfidf(args.data, corpus, staging, args.components)
            for path in sorted(staging.iterdir()):
                path.replace(output / path.name)
    else:
        from filelock import FileLock

        with FileLock(str(output / ".patentsberta.lock"), timeout=0):
            staging = output / ".patentsberta_work"
            staging.mkdir(exist_ok=True)
            build_patentsberta(corpus, staging, args.device, args.batch_size)
            (staging / "patentsberta_partial.npy").replace(output / "patentsberta.npy")
            (staging / "patentsberta_ids.parquet").replace(output / "patentsberta_ids.parquet")
            (staging / "checkpoint.json").unlink()
            staging.rmdir()
    print(f"Saved vectors and matching ID files to {output}", flush=True)


if __name__ == "__main__":
    main()
