import pytest
from fastapi.testclient import TestClient

from app.main import create_app

@pytest.fixture(scope="session")
def client():
    app = create_app()
    return TestClient(app)

def test_health_endpoint_structure(client: TestClient):
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()

    assert "status" in data
    assert data["status"] in {"ok", "degraded"}

    assert "database" in data
    assert "chroma" in data

    assert "ok" in data["database"]
    assert "ok" in data["chroma"]
    assert "row_count" in data["database"]
    assert "count" in data["chroma"]

def test_query_endpoint_rejects_empty_query(client: TestClient):
    r = client.post("/api/query", json={"query": ""})
    assert r.status_code == 422  # pydantic validation

def test_query_endpoint_success_shape(client: TestClient):
    payload = {
        "query": "What are the current macro trends mentioned in the reports?",
        "top_k": 2,
        "run_sql": False,
        "include_sources": True,
        "debug": True,
    }
    r = client.post("/api/query", json=payload)
    assert r.status_code == 200
    data = r.json()

    assert data["query"] == payload["query"]
    assert isinstance(data.get("answer"), str)

    assert "retrieved" in data
    assert isinstance(data["retrieved"], list)

    assert "sql_result" in data
    assert isinstance(data["sql_result"], dict)
    assert "sql" in data["sql_result"]
    assert "rows" in data["sql_result"]
    assert "error" in data["sql_result"]

    # debug fields should exist when debug=true
    assert "debug_prompt" in data