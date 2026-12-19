import unittest
import sys
import os
from unittest.mock import MagicMock, AsyncMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from pipecat.frames.frames import TTSSpeakFrame
from src.services.pipecat_tools import PipecatToolSuite

class TestPipecatToolsFiller(unittest.IsolatedAsyncioTestCase):
    async def test_tool_execution(self):
        mock_task = MagicMock()
        mock_task.queue_frame = AsyncMock()

        tool_suite = PipecatToolSuite(task_getter=lambda: mock_task)

        # Mock LLM service
        mock_llm = MagicMock()
        tool_suite.register_on_llm(mock_llm)

        schemas = {s.name: s.handler for s in tool_suite.get_schemas()}
        self.assertIn("lookup_patient", schemas)

        # Simulate Pipecat calling lookup_patient wrapper
        mock_params = MagicMock()
        mock_params.function_name = "lookup_patient"
        mock_params.arguments = {"name": "John Smith", "date_of_birth": "1985-03-12"}
        mock_params.result_callback = AsyncMock()

        wrapper = schemas["lookup_patient"]
        await wrapper(mock_params)

        # Assert result callback was called
        mock_params.result_callback.assert_called_once()

if __name__ == "__main__":
    unittest.main()
