from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from engine import Engine


@asynccontextmanager
async def lifespan(app):
    app.state.engine = Engine()
    yield


app = FastAPI(title="Recommend X", lifespan=lifespan)


class History(BaseModel):
    model_config = ConfigDict(extra="forbid")
    history: list[str] = Field(default_factory=list, max_length=50)
    top_k: int = Field(default=10, ge=1, le=50)


class Similar(BaseModel):
    product_id: str = Field(min_length=1, max_length=32)
    top_k: int = Field(default=10, ge=1, le=50)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/health")
def health():
    e = app.state.engine
    return {
        "products": len(e.ids),
        "features": e.model.num_feature(),
        "indexed": e.index.ntotal,
    }


def product(e, i):
    return {k: str(e.items[k].iat[int(i)]) for k in ["parent_asin", "title", "store"]}


def resolve(e, asin):
    key = asin.strip().upper()
    if key not in e.ids:
        raise HTTPException(404, "Product ID missing from the training catalog")
    return int(e.ids.get_loc(key))


@app.post("/recommend")
def recommend(body: History):
    e = app.state.engine
    history = sorted({resolve(e, x) for x in body.history})
    return {
        "model": "LambdaRank" if history else "Popularity",
        "items": [
            dict(**product(e, i), sources=src)
            for i, src in e.recommend(history, body.top_k)
        ],
    }


@app.post("/similar")
def similar(body: Similar):
    e = app.state.engine
    i = resolve(e, body.product_id)
    if not e.valid[i]:
        raise HTTPException(422, "No embedding available")
    ids = next(e.search(e.V[[i]], {i}, body.top_k))
    return {
        "model": "FAISS HNSW",
        "items": [
            dict(**product(e, j), similarity=float(e.V[i] @ e.V[j])) for j in ids
        ],
    }
