import re
import logging
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.frames.frames import (
    Frame,
    LLMTextFrame,
    TextFrame,
    TTSTextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    InterruptionFrame,
)

logger = logging.getLogger(__name__)

# Sentence and clause punctuation boundary pattern
PUNCTUATION_PATTERN = re.compile(r'([.?!,;\n]+)')


class SentenceChunkerProcessor(FrameProcessor):
    """
    Frame processor that aggregates streaming LLM tokens into sentence/clause phrases
    before passing them downstream to TTS.
    Reduces Time-To-First-Sound (TTFS) by allowing TTS to synthesize initial sentence
    chunks in <80ms while LLM continues generating subsequent text.
    """
    def __init__(self, min_phrase_chars: int = 6, **kwargs):
        super().__init__(**kwargs)
        self.min_phrase_chars = min_phrase_chars
        self._buffer = ""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, (LLMTextFrame, TextFrame)):
            if frame.text:
                self._buffer += frame.text
                await self._process_buffer(direction)

        elif isinstance(frame, (LLMFullResponseEndFrame, InterruptionFrame)):
            await self._flush_buffer(direction)
            await self.push_frame(frame, direction)

        elif isinstance(frame, LLMFullResponseStartFrame):
            self._buffer = ""
            await self.push_frame(frame, direction)

        else:
            await self.push_frame(frame, direction)

    async def _process_buffer(self, direction: FrameDirection):
        """Splits buffer at sentence/clause boundaries and pushes completed phrases downstream."""
        while True:
            match = PUNCTUATION_PATTERN.search(self._buffer)
            if not match:
                break
                
            end_pos = match.end()
            candidate_phrase = self._buffer[:end_pos]
            punct = match.group(1)
            is_terminal = any(p in punct for p in [".", "?", "!"])

            if is_terminal or len(candidate_phrase.strip()) >= self.min_phrase_chars:
                phrase = candidate_phrase.strip()
                if phrase:
                    logger.debug(f"SentenceChunker emitting phrase: '{phrase}'")
                    await self.push_frame(TextFrame(text=phrase + " "), direction)
                self._buffer = self._buffer[end_pos:]
            else:
                break

    async def _flush_buffer(self, direction: FrameDirection):
        """Flushes any remaining text in the buffer."""
        remaining = self._buffer.strip()
        if remaining:
            logger.debug(f"SentenceChunker flushing remaining text: '{remaining}'")
            await self.push_frame(TextFrame(text=remaining), direction)
        self._buffer = ""
