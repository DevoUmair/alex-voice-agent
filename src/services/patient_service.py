import logging
from typing import Dict, Any, Optional
from src.core.database import (
    db_lookup_patient,
    db_get_patient_record,
    db_check_appointment_availability,
    db_book_appointment,
    db_create_patient,
)

logger = logging.getLogger(__name__)

class PatientService:
    """Service wrapper for Patient Voice Assistant database operations."""

    async def create_patient(self, name: str = "", date_of_birth: str = "", doctor_id: str = "D101", doctor_name: str = "Dr. Sarah", **kwargs) -> Dict[str, Any]:
        """Create a new patient profile in the database."""
        logger.info(f"Creating new patient: name='{name}', dob='{date_of_birth}'")
        record = db_create_patient(name=name, date_of_birth=date_of_birth, doctor_id=doctor_id, doctor_name=doctor_name)
        return {
            "status": "created",
            "message": f"Successfully created new patient profile for {record['name']}.",
            "patient_id": record["patient_id"],
            "name": record["name"],
            "date_of_birth": record["date_of_birth"],
            "doctor_id": record["doctor_id"],
            "doctor_name": record["doctor_name"]
        }

    async def lookup_patient(self, name: str = "", date_of_birth: str = "", **kwargs) -> Dict[str, Any]:
        """Look up patient ID and doctor details using patient full name and date of birth."""
        name_clean = name.strip()
        dob_clean = date_of_birth.strip()
        if not name_clean or not dob_clean:
            return {
                "status": "error",
                "message": "Both full name AND date of birth (YYYY-MM-DD) are required to look up a patient record. Ask the patient for their date of birth before executing lookup_patient."
            }

        logger.info(f"Looking up patient: name='{name_clean}', dob='{dob_clean}'")
        record = db_lookup_patient(name=name_clean, date_of_birth=dob_clean, auto_create=False)
        if not record:
            return {
                "status": "not_found",
                "message": f"No existing patient record found for '{name_clean}' born on '{dob_clean}'.",
                "name": name_clean,
                "date_of_birth": dob_clean,
            }

        return {
            "status": "found",
            "is_new_patient": False,
            "patient_id": record["patient_id"],
            "name": record["name"],
            "date_of_birth": record["date_of_birth"],
            "doctor_id": record["doctor_id"],
            "doctor_name": record["doctor_name"],
            "message": f"Found patient record for {record['name']} (ID: {record['patient_id']})."
        }

    async def get_patient_record(self, patient_id: str = "", **kwargs) -> Dict[str, Any]:
        """Retrieve medical record details (medications, allergies, history) for a patient."""
        logger.info(f"Retrieving medical record for patient_id='{patient_id}'")
        record = db_get_patient_record(patient_id=patient_id)
        if not record:
            return {
                "status": "not_found",
                "message": f"Medical record not found for patient ID {patient_id}."
            }
        return {
            "status": "success",
            "patient_id": record["patient_id"],
            "name": record["name"],
            "doctor_name": record["doctor_name"],
            "medications": record["medications"],
            "allergies": record["allergies"],
            "history_summary": record["history_summary"]
        }

    async def check_appointment_availability(self, patient_id: str = "", doctor_id: str = "", date: str = "", **kwargs) -> Dict[str, Any]:
        """Check available appointment slots for a doctor on a specified date (YYYY-MM-DD)."""
        logger.info(f"Checking appointment slots: doctor_id='{doctor_id}', date='{date}'")
        res = db_check_appointment_availability(patient_id=patient_id, doctor_id=doctor_id, date=date)
        return {
            "status": "success",
            "patient_id": patient_id,
            "doctor_id": doctor_id,
            "date": date,
            "available_slots": res["available_slots"]
        }

    async def book_appointment(self, patient_id: str = "", doctor_id: str = "", date: str = "", time: str = "", **kwargs) -> Dict[str, Any]:
        """Book an appointment for a patient with a doctor at a specified date and time slot."""
        logger.info(f"Booking appointment: patient_id='{patient_id}', doctor_id='{doctor_id}', date='{date}', time='{time}'")
        booking_res = db_book_appointment(patient_id=patient_id, doctor_id=doctor_id, date=date, time=time)
        return booking_res

