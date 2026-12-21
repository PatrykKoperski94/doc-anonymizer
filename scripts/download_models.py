"""Build-time script to download and vendor all offline EN/PL models into ./models/.

Run this once on a build machine with internet access before running the app offline
or building the Windows PyInstaller + Inno Setup installer.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
SPACY_DIR = MODELS_DIR / "spacy"
OCR_DIR = MODELS_DIR / "ocr"
EMBED_DIR = MODELS_DIR / "embeddings"
GLINER_DIR = MODELS_DIR / "gliner"

SPACY_MODELS = [
    "en_core_web_md",
    "pl_core_news_md",
]

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
GLINER_REPO = "blinzl/gliner_multi_pii-v1-q8w"


def download_spacy_models() -> None:
    """Download EN and PL spaCy models and copy their package directories into models/spacy/."""
    SPACY_DIR.mkdir(parents=True, exist_ok=True)
    for model_name in SPACY_MODELS:
        target = SPACY_DIR / model_name
        if (target / "config.cfg").exists():
            print(f"[spacy] Already vendored: {target}")
            continue

        print(f"[spacy] Ensuring {model_name} is downloaded...")
        try:
            __import__(model_name)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "spacy", "download", model_name])

        mod = __import__(model_name)
        mod_root = Path(mod.__file__).resolve().parent
        # Find the versioned model directory inside the installed package (contains config.cfg).
        cfg_matches = list(mod_root.rglob("config.cfg"))
        if not cfg_matches:
            raise RuntimeError(f"Could not locate config.cfg inside spaCy package {model_name}")
        model_data_dir = cfg_matches[0].parent

        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(model_data_dir, target)
        print(f"[spacy] Vendored {model_name} -> {target}")


def download_ocr_models() -> None:
    """Vendor RapidOCR detection/cls models and Latin (EN+PL) PP-OCRv3 recognition model."""
    OCR_DIR.mkdir(parents=True, exist_ok=True)

    import rapidocr_onnxruntime

    pkg_models = Path(rapidocr_onnxruntime.__file__).resolve().parent / "models"
    for fname in ("ch_PP-OCRv4_det_infer.onnx", "ch_ppocr_mobile_v2.0_cls_infer.onnx"):
        src = pkg_models / fname
        dst = OCR_DIR / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            print(f"[ocr] Copied bundled {fname} -> {dst}")

    latin_onnx = OCR_DIR / "latin_PP-OCRv3_rec_infer.onnx"
    latin_dict = OCR_DIR / "latin_dict.txt"

    if latin_onnx.exists() and latin_dict.exists():
        print(f"[ocr] Already vendored Latin EN/PL OCR model in {OCR_DIR}")
        return

    # Try known public HuggingFace repositories hosting official PaddleOCR Latin ONNX exports.
    candidates = [
        # (repo_id, onnx_filename, dict_filename)
        ("SWHL/RapidOCR", "PP-OCRv3/latin_PP-OCRv3_rec_infer.onnx", "PP-OCRv3/latin_dict.txt"),
        ("deepghs/paddleocr", "rec/latin_PP-OCRv3_rec/model.onnx", "rec/latin_PP-OCRv3_rec/dict.txt"),
        ("monkt/paddleocr-onnx", "languages/latin/rec.onnx", "languages/latin/dict.txt"),
    ]

    for repo_id, onnx_file, dict_file in candidates:
        try:
            print(f"[ocr] Trying {repo_id} ({onnx_file})...")
            dl_onnx = hf_hub_download(repo_id=repo_id, filename=onnx_file)
            dl_dict = hf_hub_download(repo_id=repo_id, filename=dict_file)
            shutil.copy2(dl_onnx, latin_onnx)
            shutil.copy2(dl_dict, latin_dict)
            print(f"[ocr] Vendored Latin (EN+PL) recognition model from {repo_id}")
            return
        except Exception as exc:
            print(f"[ocr] Source {repo_id} unavailable ({exc}), trying next...")

    raise RuntimeError(
        "Failed to download Latin PP-OCRv3 ONNX recognition model from all candidate mirrors."
    )


def download_embedding_model() -> None:
    """Download quantized multilingual EN/PL ONNX embedding model via fastembed."""
    EMBED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[embeddings] Downloading {EMBEDDING_MODEL} into {EMBED_DIR}...")
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name=EMBEDDING_MODEL, cache_dir=str(EMBED_DIR))
    # Trigger lazy load and verify inference works.
    vec = next(iter(model.embed(["Test sentence", "Przykładowe zdanie po polsku"])))
    print(f"[embeddings] Ready (dim={len(vec)}) in {EMBED_DIR}")


def download_gliner_model() -> None:
    """Download weight-only 8-bit quantized multilingual PII GLiNER ONNX model (Apache-2.0, zero PyTorch)."""
    GLINER_DIR.mkdir(parents=True, exist_ok=True)
    files = [
        ("onnx/model_q8w.onnx", "model_q8w.onnx"),
        ("onnx/model_q8w.onnx_data", "model_q8w.onnx_data"),
        ("tokenizer.json", "tokenizer.json"),
        ("gliner_config.json", "gliner_config.json"),
        ("tokenizer_config.json", "tokenizer_config.json"),
        ("added_tokens.json", "added_tokens.json"),
    ]
    for src_name, dst_name in files:
        out = GLINER_DIR / dst_name
        if out.exists():
            continue
        print(f"[gliner] Downloading {GLINER_REPO}/{src_name}...")
        dl = hf_hub_download(repo_id=GLINER_REPO, filename=src_name)
        shutil.copy2(dl, out)
    print(f"[gliner] Ready in {GLINER_DIR}")


def write_sha256_manifest() -> None:
    """Compute SHA-256 hashes of all vendored model files for offline integrity checks."""
    manifest: dict[str, str] = {}
    for file_path in sorted(MODELS_DIR.rglob("*")):
        if not file_path.is_file() or file_path.name == "manifest.sha256.json":
            continue
        rel = file_path.relative_to(MODELS_DIR).as_posix()
        h = hashlib.sha256()
        with file_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        manifest[rel] = h.hexdigest()

    manifest_path = MODELS_DIR / "manifest.sha256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[manifest] Wrote {len(manifest)} file checksums to {manifest_path}")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    download_spacy_models()
    download_ocr_models()
    download_embedding_model()
    download_gliner_model()
    write_sha256_manifest()
    print("\nAll offline EN/PL models vendored and verified successfully.")


if __name__ == "__main__":
    main()
