import asyncio
import json
import logging
from typing import Any
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask, PipelineParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketTransport, FastAPIWebsocketParams
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.llm_service import LLMContext
from src.services.deepfilternet_filter import DeepFilterNetFilter
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMAssistantAggregator,
    LLMUserAggregatorParams,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.frames.frames import TTSSpeakFrame

from src.config.settings import settings
from src.core.system_prompt import get_system_prompt
from src.services.tts_service import EdgeTTSService, ChatterboxTurboTTSService, KokoroTTSService
from src.services.streaming_whisper_stt import StreamingWhisperSTTService
from src.services.parakeet_stt import ParakeetSTTService
from src.services.text_chunker import SentenceChunkerProcessor
from src.services.pipecat_tools import PipecatToolSuite
from src.utils.serializer import JSONAudioFrameSerializer
from src.core.metrics_collector import LatencyMetricsCollector
from src.processors.latency_monitor import LatencyMonitorProcessor

logger = logging.getLogger(__name__)
router = APIRouter()

# Patch Pipecat LLMContext bug to ensure IN_PROGRESS tool results are replaced
def _safe_add_function_call_result(
    self,
    *,
    function_name: str,
    tool_call_id: str,
    arguments: Any,
    result: Any,
):
    result_content = result if isinstance(result, str) else json.dumps(result)
    found_in_progress = False
    for msg in reversed(self._messages):
        content = msg.get("content")
        if isinstance(content, list):
            for item in content:
                if (
                    isinstance(item, dict)
                    and item.get("type") == "tool_result"
                    and item.get("tool_use_id") == tool_call_id
                ):
                    item["content"] = result_content
                    found_in_progress = True
                    break
        if found_in_progress:
            break

    if not found_in_progress:
        tool_result_block = {
            "type": "tool_result",
            "tool_use_id": tool_call_id,
            "content": result_content,
        }
        if self._messages and self._messages[-1].get("role") == "user":
            last_msg = self._messages[-1]
            c = last_msg.get("content")
            if isinstance(c, list):
                c.append(tool_result_block)
            else:
                last_msg["content"] = [{"type": "text", "text": c}, tool_result_block]
        else:
            self._messages.append({"role": "user", "content": [tool_result_block]})

LLMContext.add_function_call_result = _safe_add_function_call_result

@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint streaming audio/text and driving Pipecat voice pipeline task."""
    await websocket.accept()
    
    query = websocket.query_params
    vad_confidence = float(query.get("vad_confidence", 0.7))
    vad_start_secs = float(query.get("vad_start_secs", 0.2)) # 200ms Confirmation Window
    vad_stop_secs = float(query.get("vad_stop_secs", 0.60))
    vad_min_volume = float(query.get("vad_min_volume", 0.6))


    # Audio Noise Suppression Filter (DeepFilterNet)
    audio_filter = DeepFilterNetFilter()

    logger.info(f"New WebSocket client connected: STT={settings.STT_PROVIDER}, LLM={settings.LLM_PROVIDER}, TTS={settings.TTS_PROVIDER}, VAD=(conf={vad_confidence}, start={vad_start_secs}s, stop={vad_stop_secs}s, min_vol={vad_min_volume})")

    serializer = JSONAudioFrameSerializer(sample_rate=16000)

    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_in_filter=audio_filter,
            audio_out_enabled=True,
            add_wav_header=True,
            serializer=serializer,
        ),
    )

    # User-configured VAD analyzer
    vad_params = VADParams(
        confidence=vad_confidence,
        start_secs=vad_start_secs,
        stop_secs=vad_stop_secs,
        min_volume=vad_min_volume
    )
    vad_analyzer = SileroVADAnalyzer(sample_rate=16000, params=vad_params)
    vad_processor = VADProcessor(vad_analyzer=vad_analyzer)

    # 1. Instantiate STT Service based on .env settings
    if settings.use_parakeet:
        stt_provider_name = "parakeet"
        stt_model_name = settings.PARAKEET_MODEL
        stt = ParakeetSTTService(
            model_name=settings.PARAKEET_MODEL,
            device=settings.WHISPER_DEVICE,
            inference_interval_secs=0.25,
        )
    else:
        stt_provider_name = "faster-whisper"
        stt_model_name = settings.WHISPER_MODEL
        stt = StreamingWhisperSTTService(
            model=stt_model_name,
            device=settings.WHISPER_DEVICE,
            compute_type=settings.WHISPER_COMPUTE_TYPE,
            inference_interval_secs=0.25,
        )

    # 2. Instantiate LLM Service based on .env settings
    if settings.use_anthropic:
        llm_provider_name = "anthropic"
        llm_model_name = settings.ANTHROPIC_MODEL
        llm = AnthropicLLMService(
            api_key=settings.ANTHROPIC_API_KEY,
            settings=AnthropicLLMService.Settings(
                model=llm_model_name,
                enable_prompt_caching=settings.ENABLE_PROMPT_CACHING,
            )
        )
    else:
        llm_provider_name = "ollama"
        llm_model_name = settings.OLLAMA_MODEL
        llm = OLLamaLLMService(
            base_url=settings.ollama_openai_base_url,
            settings=OLLamaLLMService.Settings(model=llm_model_name),
        )

    # 3. Instantiate TTS Service based on .env settings
    if settings.use_chatterbox:
        tts_provider_name = "chatterbox"
        tts_model_name = settings.CHATTERBOX_MODEL
        tts = ChatterboxTurboTTSService(
            device=settings.CHATTERBOX_DEVICE,
            audio_prompt_path=settings.CHATTERBOX_REF_AUDIO_PATH or None,
            model_name=settings.CHATTERBOX_MODEL,
        )
    elif settings.use_kokoro:
        tts_provider_name = "kokoro"
        tts_model_name = f"{settings.KOKORO_MODEL} ({settings.KOKORO_VOICE})"
        tts = KokoroTTSService(
            voice=settings.KOKORO_VOICE,
            lang_code=settings.KOKORO_LANG_CODE,
            device=settings.CHATTERBOX_DEVICE,
            model_name=settings.KOKORO_MODEL,
        )
    elif settings.use_edge:
        tts_provider_name = "edge-tts"
        tts_model_name = f"{settings.EDGE_MODEL} ({settings.EDGE_VOICE})"
        tts = EdgeTTSService(
            voice=settings.EDGE_VOICE,
            model_name=settings.EDGE_MODEL,
        )
    else:
        # Fallback to configured settings.TTS_PROVIDER
        tts_provider_name = "chatterbox"
        tts_model_name = settings.CHATTERBOX_MODEL
        tts = ChatterboxTurboTTSService(
            device=settings.CHATTERBOX_DEVICE,
            audio_prompt_path=settings.CHATTERBOX_REF_AUDIO_PATH or None,
            model_name=settings.CHATTERBOX_MODEL,
        )

    tool_suite = PipecatToolSuite()
    tools_schema = tool_suite.get_schemas()

    GREETING_TEXT = (
        "Hello, I'm Alex, your healthcare assistant. "
        "I can help you check your patient record and schedule an appointment with your doctor. "
        "Could you please provide your full name?"
    )

    llm_context = LLMContext(
        messages=[
            {"role": "system", "content": get_system_prompt()},
            {"role": "assistant", "content": GREETING_TEXT},
        ],
        tools=tools_schema,
    )

    smart_turn = LocalSmartTurnAnalyzerV3()
    user_turn_strategies = UserTurnStrategies(
        stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=smart_turn)]
    )
    user_aggregator = LLMUserAggregator(
        context=llm_context,
        params=LLMUserAggregatorParams(
            user_turn_strategies=user_turn_strategies,
            user_turn_stop_timeout=vad_stop_secs,
        ),
    )
    assistant_aggregator = LLMAssistantAggregator(context=llm_context)

    tool_suite.register_on_llm(llm)

    text_chunker = SentenceChunkerProcessor(min_phrase_chars=6)

    metrics_collector = LatencyMetricsCollector()
    tool_suite.set_collector(metrics_collector)
    stt_latency_monitor = LatencyMonitorProcessor(
        collector=metrics_collector,
        websocket=websocket,
        llm_context=llm_context,
        stt_provider=stt_provider_name,
        stt_model=stt_model_name,
        llm_provider=llm_provider_name,
        llm_model=llm_model_name,
        tts_provider=tts_provider_name,
        tts_model=tts_model_name,
    )
    output_latency_monitor = LatencyMonitorProcessor(
        collector=metrics_collector,
        websocket=websocket,
        llm_context=llm_context,
        stt_provider=stt_provider_name,
        stt_model=stt_model_name,
        llm_provider=llm_provider_name,
        llm_model=llm_model_name,
        tts_provider=tts_provider_name,
        tts_model=tts_model_name,
    )

    pipeline = Pipeline(
        [
            transport.input(),
            vad_processor,
            stt,
            stt_latency_monitor,
            user_aggregator,
            llm,
            text_chunker,
            tts,
            output_latency_monitor,
            transport.output(),
            assistant_aggregator,
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            idle_timeout_secs=600,
        ),
    )

    tool_suite.set_task_getter(lambda: task)

    async def send_initial_greeting():
        await asyncio.sleep(0.1)
        logger.info("Sending initial voice test greeting...")
        await task.queue_frame(TTSSpeakFrame(text=GREETING_TEXT, append_to_context=False))

    asyncio.create_task(send_initial_greeting())



    runner = PipelineRunner()

    try:
        logger.info("Running Pipecat task...")
        await runner.run(task)
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected by client.")
    except Exception as e:
        logger.error(f"Error running Pipecat task: {e}", exc_info=True)
    finally:
        metrics_collector.print_session_summary()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        logger.info("Pipecat session ended.")
