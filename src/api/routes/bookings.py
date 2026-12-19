from fastapi import APIRouter
from typing import List, Dict, Any
from src.core.database import get_all_patients, get_all_appointments

router = APIRouter(prefix="/api", tags=["healthcare"])

@router.get("/patients")
async def list_patients() -> List[Dict[str, Any]]:
    """Retrieve all patients from the SQLite database."""
    return get_all_patients()

@router.get("/appointments")
@router.get("/bookings")
async def list_appointments() -> List[Dict[str, Any]]:
    """Retrieve all booked appointments from the SQLite database."""
    return get_all_appointments()



