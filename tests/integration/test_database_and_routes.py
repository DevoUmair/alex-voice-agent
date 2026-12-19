import sys
import os
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.core.database import init_db, db_book_appointment
from src.api.app import app

client = TestClient(app)

def test_database_and_routes():
    init_db()

    # Test booking appointment via DB
    rec = db_book_appointment(
        patient_id="P10042",
        doctor_id="D101",
        date="2026-08-20",
        time="14:30"
    )
    assert rec["appointment_id"] is not None

    # Test GET /api/patients endpoint
    p_resp = client.get("/api/patients")
    assert p_resp.status_code == 200
    p_data = p_resp.json()
    assert len(p_data) > 0
    assert any(p["patient_id"] == "P10042" for p in p_data)

    # Test GET /api/appointments endpoint
    a_resp = client.get("/api/appointments")
    assert a_resp.status_code == 200
    a_data = a_resp.json()
    assert len(a_data) > 0
    assert any(a["patient_id"] == "P10042" for a in a_data)

    # Test GET /health endpoint
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "online"
