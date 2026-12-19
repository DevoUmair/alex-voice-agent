import asyncio
import logging
from typing import Any, Callable, Optional
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import EndTaskFrame
from src.utils.helpers import extract_args

logger = logging.getLogger(__name__)

def safe_print(msg: str):
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode("ascii", "replace").decode("ascii"), flush=True)

class EndCallConnector:
    """Connector tool to gracefully terminate the Pipecat voice pipeline session."""
    def __init__(self, task_getter: Optional[Callable[[], Any]] = None):
        self.task_getter = task_getter

    def set_task_getter(self, task_getter: Callable[[], Any]):
        self.task_getter = task_getter

    async def end_call(self, params_or_args: Any = None, **kwargs) -> str:
        logger.info("EXECUTING END CALL TOOL: Terminating voice call pipeline...")
        safe_print("\n[TOOL EXECUTED] End Call -> Terminating voice session...\n")

        if self.task_getter:
            task = self.task_getter()
            if task:
                asyncio.create_task(self._schedule_termination(task))

        return "Ending voice call now. Goodbye!"

    async def _schedule_termination(self, task: Any):
        # Wait 4.5 seconds to allow final goodbye TTS speech audio to finish streaming to client
        await asyncio.sleep(4.5)
        logger.info("Queuing EndTaskFrame to close WebSocket voice connection.")
        await task.queue_frame(EndTaskFrame())

    def get_function_schema(self) -> FunctionSchema:
        return FunctionSchema(
            name="end_call",
            description=(
                "End and disconnect the active voice call session. "
                "ONLY call this tool when the customer explicitly says goodbye,  or indicates they want to end the call."
            ),
            properties={},
            required=[],
            handler=self.end_call,
        )
