import unittest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.core.database import init_db
from src.services.patient_service import PatientService

class TestPatientService(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        init_db()
        self.patient_service = PatientService()

    async def test_lookup_patient(self):
        res = await self.patient_service.lookup_patient(name="John Smith", date_of_birth="1985-03-12")
        self.assertEqual(res["status"], "found")
        self.assertEqual(res["patient_id"], "P10042")
        self.assertEqual(res["doctor_id"], "D101")

    async def test_get_patient_record(self):
        res = await self.patient_service.get_patient_record(patient_id="P10042")
        self.assertEqual(res["status"], "success")
        self.assertEqual(len(res["medications"]), 2)
        self.assertEqual(res["medications"][0]["name"], "Medication A")

    async def test_check_availability(self):
        res = await self.patient_service.check_appointment_availability(patient_id="P10042", doctor_id="D101", date="2026-08-25")
        self.assertEqual(res["status"], "success")
        self.assertGreater(len(res["available_slots"]), 0)

    async def test_book_appointment(self):
        res = await self.patient_service.book_appointment(patient_id="P10042", doctor_id="D101", date="2026-08-25", time="14:30")
        self.assertEqual(res["status"], "confirmed")
        self.assertTrue(res["appointment_id"].startswith("APT-"))

if __name__ == "__main__":
    unittest.main()
