import asyncio
import inspect
import logging
from typing import List, Dict, Any, Optional, Callable
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import TTSSpeakFrame

from src.connectors.end_call import EndCallConnector
from src.services.patient_service import PatientService
from src.config.settings import settings

logger = logging.getLogger(__name__)

class PipecatToolSuite:
    """Aggregates and registers healthcare Patient Voice Assistant tools into Pipecat schemas and handlers."""
    def __init__(
        self,
        task_getter: Optional[Callable[[], Any]] = None,
        collector: Optional[Any] = None,
    ):
        self.patient_service = PatientService()
        self._task_getter = task_getter
        self.collector = collector
        self.end_call_tool = EndCallConnector(task_getter=task_getter)

    def set_task_getter(self, task_getter: Callable[[], Any]):
        self._task_getter = task_getter
        self.end_call_tool.set_task_getter(task_getter)

    def set_collector(self, collector: Any):
        self.collector = collector

    def _make_tool_wrapper(self, func_name: str, handler_func: Callable):
        async def wrapper(params):
            args = dict(params.arguments) if hasattr(params, "arguments") and params.arguments else {}
            logger.info(f"Tool '{func_name}' called with args: {args}")
            is_success = True

            try:
                result = await handler_func(**args)
                logger.info(f"Tool '{func_name}' result: {result}")
                if isinstance(result, dict) and result.get("status") == "error":
                    is_success = False
            except Exception as e:
                logger.error(f"Tool '{func_name}' error: {e}", exc_info=True)
                result = {"status": "error", "message": str(e)}
                is_success = False

            if self.collector and hasattr(self.collector, "record_tool_execution"):
                self.collector.record_tool_execution(func_name, args, result, is_success)

            if hasattr(params, "result_callback") and params.result_callback:
                await params.result_callback(result)
            return result
        return wrapper

    def get_schemas(self) -> List[FunctionSchema]:
        return [
            FunctionSchema(
                name="lookup_patient",
                description="Look up patient record and doctor details by patient full name and date of birth (YYYY-MM-DD). If the patient is not found, automatically registers a new patient profile.",
                properties={
                    "name": {"type": "string", "description": "Patient full name (e.g. John Smith)."},
                    "date_of_birth": {"type": "string", "description": "Patient date of birth (e.g. 1985-03-12)."}
                },
                required=["name", "date_of_birth"],
                handler=self._make_tool_wrapper("lookup_patient", self.patient_service.lookup_patient),
            ),
            FunctionSchema(
                name="create_patient",
                description="Register a new patient profile in the healthcare system with full name, date of birth, and assigned doctor.",
                properties={
                    "name": {"type": "string", "description": "New patient full name."},
                    "date_of_birth": {"type": "string", "description": "Date of birth (e.g. 1995-01-01)."},
                    "doctor_id": {"type": "string", "description": "Assigned doctor ID (default: D101)."},
                    "doctor_name": {"type": "string", "description": "Assigned doctor name (default: Dr. Sarah)."}
                },
                required=["name", "date_of_birth"],
                handler=self._make_tool_wrapper("create_patient", self.patient_service.create_patient),
            ),
            FunctionSchema(
                name="get_patient_record",
                description="Retrieve medical record details (medications, dosage, frequency, allergies, medical history summary) for a patient using patient_id.",
                properties={
                    "patient_id": {"type": "string", "description": "Patient ID (e.g. P10042)."}
                },
                required=["patient_id"],
                handler=self._make_tool_wrapper("get_patient_record", self.patient_service.get_patient_record),
            ),
            FunctionSchema(
                name="check_appointment_availability",
                description="Check open appointment time slots for a doctor on a specific date (YYYY-MM-DD).",
                properties={
                    "patient_id": {"type": "string", "description": "Patient ID."},
                    "doctor_id": {"type": "string", "description": "Doctor ID (e.g. D101)."},
                    "date": {"type": "string", "description": "Appointment date in YYYY-MM-DD format (e.g. 2026-08-20)."}
                },
                required=["patient_id", "doctor_id", "date"],
                handler=self._make_tool_wrapper("check_appointment_availability", self.patient_service.check_appointment_availability),
            ),
            FunctionSchema(
                name="book_appointment",
                description="Book a confirmed appointment for a patient with a doctor at a specified date and time slot.",
                properties={
                    "patient_id": {"type": "string", "description": "Patient ID."},
                    "doctor_id": {"type": "string", "description": "Doctor ID."},
                    "date": {"type": "string", "description": "Appointment date in YYYY-MM-DD format."},
                    "time": {"type": "string", "description": "Appointment time slot (e.g. 14:30)."}
                },
                required=["patient_id", "doctor_id", "date", "time"],
                handler=self._make_tool_wrapper("book_appointment", self.patient_service.book_appointment),
            ),
            self.end_call_tool.get_function_schema(),
        ]

    def register_on_llm(self, llm_service: Any):
        self._llm_service = llm_service
        logger.info(f"Registered {len(self.get_schemas())} healthcare tools natively via FunctionSchemas.")


