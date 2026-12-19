import sqlite3
import logging
import json
import random
from typing import List, Dict, Any, Optional
from datetime import datetime
from src.config.settings import settings

logger = logging.getLogger(__name__)

def get_db_connection():
    """Returns a SQLite connection with dict-like row access."""
    conn = sqlite3.connect(settings.SQLITE_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the SQLite database tables for healthcare patient records and appointments."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Patients Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            patient_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            date_of_birth TEXT NOT NULL,
            doctor_id TEXT NOT NULL,
            doctor_name TEXT NOT NULL,
            medications_json TEXT,
            allergies_json TEXT,
            history_summary TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    # 2. Appointments Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS appointments (
            appointment_id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            patient_name TEXT,
            doctor_id TEXT NOT NULL,
            doctor_name TEXT,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            status TEXT DEFAULT 'confirmed',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
        );
    """)

    # 3. Doctor Availability Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS doctor_availability (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doctor_id TEXT NOT NULL,
            date TEXT NOT NULL,
            time_slot TEXT NOT NULL,
            is_booked INTEGER DEFAULT 0
        );
    """)

    conn.commit()

    # Seed sample patient data if empty
    cursor.execute("SELECT COUNT(*) FROM patients")
    if cursor.fetchone()[0] == 0:
        meds_john = json.dumps([
            {"name": "Medication A", "dosage": "10mg", "frequency": "once daily"},
            {"name": "Vitamin D3", "dosage": "1000 IU", "frequency": "once daily"}
        ])
        allergies_john = json.dumps(["Penicillin", "Dust Mites"])
        
        meds_jane = json.dumps([
            {"name": "Lisinopril", "dosage": "20mg", "frequency": "once daily"},
            {"name": "Albuterol Inhaler", "dosage": "90mcg", "frequency": "as needed"}
        ])
        allergies_jane = json.dumps(["Sulfa drugs"])

        meds_robert = json.dumps([
            {"name": "Metformin", "dosage": "500mg", "frequency": "twice daily"}
        ])
        allergies_robert = json.dumps(["Latex"])

        cursor.execute("""
            INSERT INTO patients (patient_id, name, date_of_birth, doctor_id, doctor_name, medications_json, allergies_json, history_summary)
            VALUES 
            ('P10042', 'John Smith', '1985-03-12', 'D101', 'Dr. Sarah', ?, ?, 'Hypertension management, routine annual checkup, mild seasonal allergies.'),
            ('P10043', 'Jane Doe', '1990-05-20', 'D102', 'Dr. Michael', ?, ?, 'Mild asthma, routine physical examination.'),
            ('P10044', 'Robert Johnson', '1978-11-05', 'D101', 'Dr. Sarah', ?, ?, 'Type 2 diabetes routine follow-up, quarterly lab monitoring.')
        """, (meds_john, allergies_john, meds_jane, allergies_jane, meds_robert, allergies_robert))
        conn.commit()

    # Seed sample doctor availability if empty
    cursor.execute("SELECT COUNT(*) FROM doctor_availability")
    if cursor.fetchone()[0] == 0:
        sample_slots = [
            ("D101", "2026-08-20", "09:30", 0),
            ("D101", "2026-08-20", "11:00", 0),
            ("D101", "2026-08-20", "14:30", 1), # Booked by initial sample appointment
            ("D101", "2026-08-21", "10:00", 0),
            ("D101", "2026-08-21", "15:00", 0),
            ("D101", "2026-08-22", "09:00", 0),
            ("D101", "2026-08-22", "11:30", 0),
            ("D102", "2026-08-20", "10:30", 0),
            ("D102", "2026-08-20", "13:00", 0),
            ("D102", "2026-08-21", "09:00", 0),
            ("D102", "2026-08-21", "14:00", 0),
        ]
        cursor.executemany("""
            INSERT INTO doctor_availability (doctor_id, date, time_slot, is_booked)
            VALUES (?, ?, ?, ?)
        """, sample_slots)
        conn.commit()

    # Seed initial sample appointment if empty
    cursor.execute("SELECT COUNT(*) FROM appointments")
    if cursor.fetchone()[0] == 0:
        cursor.execute("""
            INSERT INTO appointments (appointment_id, patient_id, patient_name, doctor_id, doctor_name, date, time, status, created_at)
            VALUES ('APT-58321', 'P10042', 'John Smith', 'D101', 'Dr. Sarah', '2026-08-20', '14:30', 'confirmed', CURRENT_TIMESTAMP)
        """)
        conn.commit()

    conn.close()
    logger.info(f"SQLite healthcare database initialized at {settings.SQLITE_DB_PATH}")


def db_create_patient(
    name: str,
    date_of_birth: str,
    doctor_id: str = "D101",
    doctor_name: str = "Dr. Sarah"
) -> Dict[str, Any]:
    """Create a new patient record in the SQLite database."""
    conn = get_db_connection()
    cursor = conn.cursor()

    name_clean = name.strip().title()
    dob_clean = date_of_birth.strip()
    patient_id = f"P{random.randint(10045, 99999)}"

    meds_json = json.dumps([])
    allergies_json = json.dumps([])
    history_summary = "New patient registration. Initial consultation scheduled."

    cursor.execute("""
        INSERT INTO patients (patient_id, name, date_of_birth, doctor_id, doctor_name, medications_json, allergies_json, history_summary)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (patient_id, name_clean, dob_clean, doctor_id, doctor_name, meds_json, allergies_json, history_summary))

    conn.commit()
    conn.close()

    logger.info(f"Created new patient profile: {patient_id} ({name_clean}, DOB: {dob_clean})")
    return {
        "patient_id": patient_id,
        "name": name_clean,
        "date_of_birth": dob_clean,
        "doctor_id": doctor_id,
        "doctor_name": doctor_name,
        "is_new_patient": True
    }


def db_lookup_patient(name: str, date_of_birth: str, auto_create: bool = False) -> Optional[Dict[str, Any]]:
    """Look up patient record by name and date of birth."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Clean inputs
    name_clean = name.strip()
    dob_clean = date_of_birth.strip()

    if not name_clean or not dob_clean:
        conn.close()
        return None

    cursor.execute("""
        SELECT patient_id, name, date_of_birth, doctor_id, doctor_name
        FROM patients
        WHERE LOWER(name) = LOWER(?) AND (date_of_birth = ? OR LOWER(date_of_birth) = LOWER(?))
    """, (name_clean, dob_clean, dob_clean))

    row = cursor.fetchone()
    conn.close()

    if row:
        res = dict(row)
        res["is_new_patient"] = False
        return res
    
    # Fuzzy check matching both first/last name AND dob
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT patient_id, name, date_of_birth, doctor_id, doctor_name FROM patients")
    all_patients = cursor.fetchall()
    conn.close()

    for p in all_patients:
        p_dict = dict(p)
        if name_clean.lower() in p_dict["name"].lower() and dob_clean and (dob_clean in p_dict["date_of_birth"]):
            p_dict["is_new_patient"] = False
            return p_dict

    if auto_create:
        return db_create_patient(name=name_clean, date_of_birth=dob_clean)

    return None


def db_get_patient_record(patient_id: str) -> Optional[Dict[str, Any]]:
    """Get full patient medical record (medications, allergies, history summary)."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id.strip(),))
    row = cursor.fetchone()
    conn.close()

    if not row:
        return None

    data = dict(row)
    data["medications"] = json.loads(data.pop("medications_json", "[]") or "[]")
    data["allergies"] = json.loads(data.pop("allergies_json", "[]") or "[]")
    return data


def db_check_appointment_availability(patient_id: str, doctor_id: str, date: str) -> Dict[str, Any]:
    """Check available appointment time slots for a given doctor and date."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT time_slot FROM doctor_availability
        WHERE doctor_id = ? AND date = ? AND is_booked = 0
        ORDER BY time_slot ASC
    """, (doctor_id.strip(), date.strip()))

    rows = cursor.fetchall()
    conn.close()

    slots = [r["time_slot"] for r in rows]
    if not slots:
        # Default fallback slots if specific date isn't pre-populated in doctor_availability table
        slots = ["09:30", "11:00", "14:30"]

    return {
        "doctor_id": doctor_id,
        "date": date,
        "available_slots": slots
    }


def db_book_appointment(patient_id: str, doctor_id: str, date: str, time: str) -> Dict[str, Any]:
    """Book an appointment for a patient with a doctor at a specified date and time."""
    patient_id_clean = (patient_id or "").strip()
    doctor_id_clean = (doctor_id or "").strip()
    date_clean = (date or "").strip()
    time_clean = (time or "").strip()

    logger.info(f"db_book_appointment called: patient_id={patient_id_clean!r} doctor_id={doctor_id_clean!r} date={date_clean!r} time={time_clean!r}")

    conn = get_db_connection()
    cursor = conn.cursor()

    # Look up patient by patient_id
    cursor.execute("SELECT patient_id, name, doctor_name FROM patients WHERE patient_id = ?", (patient_id_clean,))
    patient_row = cursor.fetchone()

    if not patient_row and patient_id_clean:
        # Fallback: maybe the LLM passed a name instead of an ID
        cursor.execute("SELECT patient_id, name, doctor_name FROM patients WHERE LOWER(name) = LOWER(?)", (patient_id_clean,))
        patient_row = cursor.fetchone()

    if patient_row:
        resolved_patient_id = patient_row["patient_id"]
        patient_name = patient_row["name"]
        doctor_name_resolved = patient_row["doctor_name"]
    else:
        # Patient truly not found — should not happen if lookup_patient was called first
        # Use the provided doctor_id to find the doctor name
        logger.warning(f"Patient ID '{patient_id_clean}' not found during booking. Using provided values.")
        resolved_patient_id = patient_id_clean
        patient_name = patient_id_clean  # best we can do
        doctor_name_resolved = "Dr. Sarah"  # sensible default

    # Override doctor_name with the one actually stored for the resolved patient
    # But if doctor_id provided, try to look it up
    if doctor_id_clean:
        cursor.execute("SELECT doctor_name FROM patients WHERE doctor_id = ? LIMIT 1", (doctor_id_clean,))
        doc_row = cursor.fetchone()
        if doc_row:
            doctor_name_resolved = doc_row["doctor_name"]

    while True:
        appointment_id = f"APT-{random.randint(10000, 99999)}"
        cursor.execute("SELECT 1 FROM appointments WHERE appointment_id = ?", (appointment_id,))
        if not cursor.fetchone():
            break

    created_at = datetime.utcnow().isoformat()

    cursor.execute("""
        INSERT INTO appointments (appointment_id, patient_id, patient_name, doctor_id, doctor_name, date, time, status, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, 'confirmed', ?)
    """, (appointment_id, resolved_patient_id, patient_name, doctor_id_clean, doctor_name_resolved, date_clean, time_clean, created_at))

    # Mark slot as booked if present in doctor_availability
    cursor.execute("""
        UPDATE doctor_availability SET is_booked = 1
        WHERE doctor_id = ? AND date = ? AND time_slot = ?
    """, (doctor_id_clean, date_clean, time_clean))

    conn.commit()
    conn.close()

    logger.info(f"Appointment booked: {appointment_id} for '{patient_name}' (ID: {resolved_patient_id}) with '{doctor_name_resolved}' on {date_clean} at {time_clean}")

    return {
        "appointment_id": appointment_id,
        "patient_id": resolved_patient_id,
        "patient_name": patient_name,
        "doctor_id": doctor_id_clean,
        "doctor_name": doctor_name_resolved,
        "date": date_clean,
        "time": time_clean,
        "status": "confirmed",
        "message": f"Successfully booked appointment #{appointment_id} with {doctor_name_resolved} for {date_clean} at {time_clean}."
    }


def get_all_patients() -> List[Dict[str, Any]]:
    """Retrieve all patients from the SQLite database."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT patient_id, name, date_of_birth, doctor_id, doctor_name, history_summary FROM patients")
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_appointments() -> List[Dict[str, Any]]:
    """Retrieve all booked appointments sorted by creation time."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM appointments ORDER BY created_at DESC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]




