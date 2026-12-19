import json
import base64
import logging
from typing import Optional, Union
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.frames.frames import (
    Frame,
    TextFrame,
    LLMTextFrame,
    TTSTextFrame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    TTSAudioRawFrame,
    SpeechOutputAudioRawFrame,
    TranscriptionFrame,
    InterimTranscriptionFrame,
    FunctionCallsStartedFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    InterruptionFrame,
    ErrorFrame,
)

logger = logging.getLogger(__name__)

class MetricsFrame(Frame):
    """Custom Frame wrapping JSON metrics payload for safe, non-LLM transport serialization."""
    def __init__(self, data: dict):
        super().__init__()
        self.data = data


class JSONAudioFrameSerializer(FrameSerializer):
    """
    Custom Frame Serializer for browser WebSocket client.
    Handles text, transcripts, tool calls, status events, and binary/base64 audio frames.
    """
    def __init__(self, sample_rate: int = 16000):
        super().__init__()
        self.sample_rate = sample_rate

    async def setup(self, frame: Optional[object] = None):
        """Setup serializer state."""
        pass

    async def deserialize(self, data: Union[str, bytes]) -> Optional[Frame]:
        """
        Deserializes WebSocket message from client into Pipecat Frame.
        Supports binary PCM audio bytes or JSON text objects.
        """
        if isinstance(data, bytes):
            # Binary raw PCM 16kHz 1-channel audio from microphone
            return InputAudioRawFrame(audio=data, sample_rate=self.sample_rate, num_channels=1)

        if isinstance(data, str):
            try:
                payload = json.loads(data)
                msg_type = payload.get("type")

                if msg_type == "audio":
                    b64_data = payload.get("data", "")
                    audio_bytes = base64.b64decode(b64_data)
                    return InputAudioRawFrame(audio=audio_bytes, sample_rate=self.sample_rate, num_channels=1)

                elif msg_type == "text" or msg_type == "message":
                    text_content = payload.get("text", "")
                    if text_content:
                        return TextFrame(text=text_content)

                elif msg_type == "ping":
                    return None

            except Exception as e:
                logger.error(f"Error deserializing JSON WebSocket data: {e}")

        return None

    async def serialize(self, frame: Frame) -> Optional[Union[str, bytes]]:
        """
        Serializes Pipecat Frame into JSON or binary output for WebSocket client.
        """
        if isinstance(frame, MetricsFrame):
            return json.dumps(frame.data)

        # Audio Frames (TTS or Speech Output)
        elif isinstance(frame, (TTSAudioRawFrame, OutputAudioRawFrame, SpeechOutputAudioRawFrame)):
            if hasattr(frame, "audio") and frame.audio:
                b64_audio = base64.b64encode(frame.audio).decode("utf-8")
                return json.dumps({
                    "type": "audio",
                    "data": b64_audio,
                    "sample_rate": getattr(frame, "sample_rate", self.sample_rate),
                })

        # Text Responses from LLM / TTS
        elif isinstance(frame, (TextFrame, LLMTextFrame, TTSTextFrame)):
            if frame.text and frame.text.strip():
                clean_text = frame.text.strip()
                if clean_text == self._last_text:
                    return None
                self._last_text = clean_text
                return json.dumps({
                    "type": "text",
                    "text": clean_text,
                })

        # Speech-to-Text Transcripts
        elif isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)):
            is_final = isinstance(frame, TranscriptionFrame)
            return json.dumps({
                "type": "transcript",
                "text": frame.text,
                "user": True,
                "final": is_final,
            })

        # Tool Call Status Events
        elif isinstance(frame, FunctionCallsStartedFrame):
            calls = getattr(frame, "function_calls", [])
            fn_name = getattr(calls[0], "function_name", "tool") if calls else "tool"
            fn_args = getattr(calls[0], "arguments", {}) if calls else {}
            call_id = getattr(calls[0], "tool_call_id", fn_name) if calls else fn_name
            return json.dumps({
                "type": "tool_call",
                "status": "started",
                "name": fn_name,
                "call_id": call_id,
                "args": fn_args,
            })

        elif isinstance(frame, FunctionCallInProgressFrame):
            fn_name = getattr(frame, "function_name", "tool")
            call_id = getattr(frame, "tool_call_id", fn_name)
            return json.dumps({
                "type": "tool_call",
                "status": "started",
                "name": fn_name,
                "call_id": call_id,
                "args": getattr(frame, "arguments", {}),
            })

        elif isinstance(frame, FunctionCallResultFrame):
            fn_name = getattr(frame, "function_name", "tool")
            call_id = getattr(frame, "tool_call_id", fn_name)
            raw_result = getattr(frame, "result", "")
            # Parse result string back to object for clean UI display
            try:
                parsed_result = json.loads(raw_result) if isinstance(raw_result, str) else raw_result
            except Exception:
                parsed_result = raw_result
            return json.dumps({
                "type": "tool_call",
                "status": "completed",
                "name": fn_name,
                "call_id": call_id,
                "result": parsed_result,
            })

        # Voice Activity Detection (VAD) Events
        elif isinstance(frame, (UserStartedSpeakingFrame, VADUserStartedSpeakingFrame)):
            return json.dumps({"type": "vad", "event": "user_started_speaking"})

        elif isinstance(frame, (UserStoppedSpeakingFrame, VADUserStoppedSpeakingFrame)):
            return json.dumps({"type": "vad", "event": "user_stopped_speaking"})

        # Bot Speaking State Events
        elif isinstance(frame, (BotStartedSpeakingFrame, TTSStartedFrame)):
            return json.dumps({"type": "bot_status", "status": "speaking"})

        elif isinstance(frame, (BotStoppedSpeakingFrame, TTSStoppedFrame)):
            return json.dumps({"type": "bot_status", "status": "idle"})

        # Pipeline Interruption / Barge-in
        elif isinstance(frame, InterruptionFrame):
            return json.dumps({"type": "pipeline_event", "event": "interruption"})

        # Pipeline Errors
        elif isinstance(frame, ErrorFrame):
            return json.dumps({
                "type": "error",
                "error": getattr(frame, "error", "Unknown pipeline error"),
            })

        return None
