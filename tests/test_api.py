from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import app


@pytest.fixture(scope="module")
def client():
    if not Path("data/ranker.txt").exists():
        pytest.skip("Build or import the catalog first")
    with TestClient(app) as c:
        yield c


def test_ready(client):
    assert client.get("/health").json()["features"] == 44
    assert client.get("/").status_code == 200


def test_warm(client):
    history = ["B000050FDE", "B085BB7B1M"]
    r = client.post("/recommend", json={"history": history}).json()
    ids = {i["parent_asin"] for i in r["items"]}
    assert len(ids) == 10 and ids.isdisjoint(history) and r["model"] == "LambdaRank"


def test_fallback(client):
    assert client.post("/recommend", json={}).json()["model"] == "Popularity"


def test_invalid(client):
    for data, status in [
        ({"user_index": 125}, 422),
        ({"top_k": 0}, 422),
        ({"history": ["missing"]}, 404),
    ]:
        assert client.post("/recommend", json=data).status_code == status


def test_similar(client):
    asin = "B000050FDE"
    result = client.post("/similar", json={"product_id": asin}).json()
    assert len(result["items"]) == 10 and all(
        p["parent_asin"] != asin for p in result["items"]
    )


def test_history_is_a_set(client):
    ids = ["B07GDBN9LB", "B07S8F3LRC"]
    original = client.post("/recommend", json={"history": ids})
    repeated = client.post("/recommend", json={"history": [ids[1], ids[0], ids[1]]})
    assert original.status_code == repeated.status_code == 200
    assert original.json() == repeated.json()


def test_missing_product(client):
    assert client.post("/similar", json={"product_id": "missing"}).status_code == 404
