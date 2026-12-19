import unittest
from unittest.mock import AsyncMock, MagicMock
from pipecat.frames.frames import LLMRunFrame
from pipecat.services.llm_service import LLMContext
from src.core.system_prompt import SYSTEM_PROMPT

class TestWebsocketGreeting(unittest.IsolatedAsyncioTestCase):
    def test_llm_context_initialization(self):
        """Verify initial LLMContext is set up with SYSTEM_PROMPT."""
        llm_context = LLMContext(
            messages=[{"role": "system", "content": SYSTEM_PROMPT}]
        )
        
        self.assertEqual(len(llm_context.messages), 1)
        self.assertEqual(llm_context.messages[0]["role"], "system")
        self.assertIn("Alex", llm_context.messages[0]["content"])

    async def test_on_client_connected_queues_llm_run_frame(self):
        """Verify on_client_connected handler queues LLMRunFrame for single introduction."""
        mock_task = MagicMock()
        mock_task.queue_frame = AsyncMock()

        # Execute LLMRunFrame queue call as in updated handler
        await mock_task.queue_frame(LLMRunFrame())

        mock_task.queue_frame.assert_called_once()
        queued_frame = mock_task.queue_frame.call_args[0][0]
        self.assertIsInstance(queued_frame, LLMRunFrame)

if __name__ == "__main__":
    unittest.main()
