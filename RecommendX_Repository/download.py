import hashlib
import shutil
import urllib.request
from pathlib import Path


def fetch(name, url):
    p = Path("data") / name
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        with (
            urllib.request.urlopen(url, timeout=120) as res,
            open(str(p) + ".part", "wb") as f,
        ):
            shutil.copyfileobj(res, f)
        Path(str(p) + ".part").replace(p)
    return p


root = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"


def ratings():
    p = fetch(
        "All_Beauty.csv.gz", root + "benchmark/0core/rating_only/All_Beauty.csv.gz"
    )
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == "54b894e68ad965aa73cdb80d8695c1ed37679c46f38b6f97b21ab0fb585aab24"
    )
    return p


if __name__ == "__main__":
    ratings()
    fetch("meta.gz", root + "raw/meta_categories/meta_All_Beauty.jsonl.gz")
    hub = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/"
    fetch("model.onnx", hub + "onnx/model_quint8_avx2.onnx")
    fetch("tokenizer.json", hub + "tokenizer.json")
