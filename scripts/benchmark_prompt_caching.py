import os
import sys
import time
import asyncio
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from anthropic import AsyncAnthropic
from src.core.system_prompt import get_system_prompt
from src.services.pipecat_tools import PipecatToolSuite

load_dotenv()
api_key = os.getenv("ANTHROPIC_API_KEY")
model_name = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")

tool_suite = PipecatToolSuite()
schemas = tool_suite.get_schemas()

# Convert FunctionSchemas to Anthropic tool definitions format
anthropic_tools = []
for schema in schemas:
    anthropic_tools.append({
        "name": schema.name,
        "description": schema.description,
        "input_schema": {
            "type": "object",
            "properties": schema.properties,
            "required": schema.required,
        }
    })

# Attach prompt cache breakpoint (cache_control={"type": "ephemeral"}) to system prompt & last tool
system_prompt_cached = [
    {
        "type": "text",
        "text": get_system_prompt(),
        "cache_control": {"type": "ephemeral"}
    }
]

if anthropic_tools:
    anthropic_tools[-1]["cache_control"] = {"type": "ephemeral"}

TEST_CONVERSATION_TURNS = [
    "Hello! I'd like to check my patient record and schedule an appointment.",
    "My name is John Smith.",
    "My date of birth is March 12, 1985.",
    "I'd like to book an appointment for August 22nd.",
    "2:30 PM works great.",
    "Yes, please confirm and book it.",
    "Thank you very much! Have a great day."
]


async def run_prompt_caching_benchmark(target_model: str):
    if not api_key:
        print("Error: ANTHROPIC_API_KEY is not set.")
        return

    print("==================================================================")
    print(f" Running Anthropic Prompt Caching Benchmark ({target_model})")
    print("==================================================================")

    client = AsyncAnthropic(api_key=api_key)
    messages = []
    ttft_list = []

    for turn_idx, user_input in enumerate(TEST_CONVERSATION_TURNS, start=1):
        messages.append({"role": "user", "content": user_input})
        
        t0 = time.perf_counter()
        t1_first_token = None

        try:
            async with client.beta.messages.stream(
                model=target_model,
                max_tokens=200,
                system=system_prompt_cached,
                tools=anthropic_tools,
                messages=messages,
                extra_headers={"anthropic-beta": "prompt-caching-2024-07-31"},
            ) as stream:
                async for text_chunk in stream.text_stream:
                    if t1_first_token is None:
                        t1_first_token = time.perf_counter()

            t2_end = time.perf_counter()
            ttft_ms = (t1_first_token - t0) * 1000.0 if t1_first_token else (t2_end - t0) * 1000.0
            ttft_list.append(ttft_ms)

            final_msg = await stream.get_final_message()
            u = final_msg.usage
            input_tokens = u.input_tokens
            cache_creation = getattr(u, "cache_creation_input_tokens", 0) or 0
            cache_read = getattr(u, "cache_read_input_tokens", 0) or 0

            print(f"\n[TURN {turn_idx}] User: '{user_input}'")
            print(f"  • TTFT Latency      : {ttft_ms:.2f} ms")
            print(f"  • Input Tokens      : {input_tokens}")
            print(f"  • Cache Creation    : {cache_creation} tokens")
            print(f"  • Cache Read Tokens : {cache_read} tokens")

            # Handle assistant response in context
            assistant_content = []
            tool_calls = []
            for block in final_msg.content:
                if block.type == "text":
                    assistant_content.append({"type": "text", "text": block.text})
                elif block.type == "tool_use":
                    assistant_content.append({"type": "tool_use", "id": block.id, "name": block.name, "input": block.input})
                    tool_calls.append(block)

            messages.append({"role": "assistant", "content": assistant_content})

            # If tool calls were generated, simulate tool execution and feed tool_result
            if tool_calls:
                tool_results_content = []
                for tc in tool_calls:
                    res_str = json.dumps({"status": "success", "message": f"Executed {tc.name}"})
                    tool_results_content.append({"type": "tool_result", "tool_use_id": tc.id, "content": res_str})
                messages.append({"role": "user", "content": tool_results_content})

                # Call LLM Pass #2 for tool result
                t0_pass2 = time.perf_counter()
                t1_pass2 = None
                async with client.beta.messages.stream(
                    model=target_model,
                    max_tokens=200,
                    system=system_prompt_cached,
                    tools=anthropic_tools,
                    messages=messages,
                    extra_headers={"anthropic-beta": "prompt-caching-2024-07-31"},
                ) as stream2:
                    async for text_chunk in stream2.text_stream:
                        if t1_pass2 is None:
                            t1_pass2 = time.perf_counter()

                t2_pass2 = time.perf_counter()
                ttft_pass2 = (t1_pass2 - t0_pass2) * 1000.0 if t1_pass2 else (t2_pass2 - t0_pass2) * 1000.0
                ttft_list.append(ttft_pass2)
                final_msg2 = await stream2.get_final_message()
                u2 = final_msg2.usage
                c_read2 = getattr(u2, "cache_read_input_tokens", 0) or 0
                print(f"  • Tool Pass #2 TTFT : {ttft_pass2:.2f} ms | Cache Read: {c_read2} tokens")

                assistant_content2 = []
                for block in final_msg2.content:
                    if block.type == "text":
                        assistant_content2.append({"type": "text", "text": block.text})
                if assistant_content2:
                    messages.append({"role": "assistant", "content": assistant_content2})

        except Exception as e:
            print(f"Error on turn {turn_idx}: {e}")

    if ttft_list:
        ttft_list.sort()
        p50 = ttft_list[len(ttft_list) // 2]
        p95 = ttft_list[int(len(ttft_list) * 0.95)]
        p99 = ttft_list[-1]
        print("\n==================================================================")
        print(f" PROMPT CACHING BENCHMARK LATENCY SUMMARY ({target_model})")
        print("------------------------------------------------------------------")
        print(f" LLM TTFT P50 (Median) : {p50:.2f} ms")
        print(f" LLM TTFT P95 (95th %) : {p95:.2f} ms")
        print(f" LLM TTFT P99 (99th %) : {p99:.2f} ms")
        print("==================================================================")


async def main():
    import json
    global json
    print("Testing Sonnet 4.5...")
    await run_prompt_caching_benchmark("claude-sonnet-4-5-20250929")
    print("\nTesting Haiku 4.5...")
    await run_prompt_caching_benchmark("claude-haiku-4-5-20251001")

if __name__ == "__main__":
    import json
    asyncio.run(main())
