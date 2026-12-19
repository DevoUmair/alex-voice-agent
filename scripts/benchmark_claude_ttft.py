import os
import time
import asyncio
from dotenv import load_dotenv
from anthropic import AsyncAnthropic

load_dotenv()
api_key = os.getenv("ANTHROPIC_API_KEY")
default_model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929")

SYSTEM_PROMPT = (
    "You are Alex, a warm, empathetic, and professional AI healthcare assistant. "
    "Keep your spoken voice responses concise, conversational, and natural (1 to 2 short sentences per turn)."
)
USER_MESSAGE = "Hello, I'd like to check my patient record and schedule an appointment."


async def measure_claude_ttft(model_name: str, system_prompt: str, user_message: str):
    print(f"\n==================================================")
    print(f" Testing Model: {model_name}")
    print(f" System Prompt Length: {len(system_prompt)} chars (~{len(system_prompt)//4} tokens)")
    print(f" User Message: '{user_message}'")
    print(f" Tools: NONE (Minimal Context)")
    print(f"==================================================")

    client = AsyncAnthropic(api_key=api_key)

    t0_request_start = time.perf_counter()
    t1_first_token = None
    t2_generation_end = None
    first_chunk_text = ""
    full_text = ""

    try:
        async with client.messages.stream(
            model=model_name,
            max_tokens=150,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        ) as stream:
            async for text_chunk in stream.text_stream:
                if t1_first_token is None:
                    t1_first_token = time.perf_counter()
                    first_chunk_text = text_chunk
                full_text += text_chunk

        t2_generation_end = time.perf_counter()

        ttft_ms = (t1_first_token - t0_request_start) * 1000.0 if t1_first_token else 0.0
        generation_ms = (t2_generation_end - t1_first_token) * 1000.0 if t1_first_token else 0.0
        total_time_ms = (t2_generation_end - t0_request_start) * 1000.0

        print(f"\n[LATENCY MEASUREMENT RESULTS]")
        print(f"  • TTFT (Request Start -> 1st Token) : {ttft_ms:.2f} ms")
        print(f"  • Generation Time (1st -> End)     : {generation_ms:.2f} ms")
        print(f"  • Total Time (Request -> End)       : {total_time_ms:.2f} ms")
        print(f"\n[RESPONSE]")
        print(f"  First Chunk : '{first_chunk_text}'")
        print(f"  Full Text   : '{full_text.strip()}'")

        # Get final token usage metrics if available
        final_message = await stream.get_final_message()
        if hasattr(final_message, "usage"):
            u = final_message.usage
            print(f"\n[TOKEN USAGE]")
            print(f"  • Input Tokens  : {u.input_tokens}")
            print(f"  • Output Tokens : {u.output_tokens}")
            if hasattr(u, "cache_read_input_tokens"):
                print(f"  • Cached Tokens : {u.cache_read_input_tokens}")

        return ttft_ms

    except Exception as e:
        print(f"ERROR testing {model_name}: {e}")
        return 0.0


async def main():
    if not api_key:
        print("Error: ANTHROPIC_API_KEY is not set in .env file.")
        return

    print("Running Claude Minimal Context TTFT Benchmark...")
    
    # Test configured model
    await measure_claude_ttft(default_model, SYSTEM_PROMPT, USER_MESSAGE)

    # If configured model is Sonnet, also test Haiku for comparison
    haiku_model = "claude-haiku-4-5-20251001"
    if default_model != haiku_model:
        await measure_claude_ttft(haiku_model, SYSTEM_PROMPT, USER_MESSAGE)


if __name__ == "__main__":
    asyncio.run(main())
