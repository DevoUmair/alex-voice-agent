import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.services.pipecat_tools import PipecatToolSuite

def test_healthcare_tool_suite_schemas():
    suite = PipecatToolSuite()
    schemas = suite.get_schemas()
    assert len(schemas) == 6
    schema_names = [s.name for s in schemas]
    assert "lookup_patient" in schema_names
    assert "create_patient" in schema_names
    assert "get_patient_record" in schema_names
    assert "check_appointment_availability" in schema_names
    assert "book_appointment" in schema_names
    assert "end_call" in schema_names
