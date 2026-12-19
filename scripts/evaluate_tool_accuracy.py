#!/usr/bin/env python3
"""
Automated Tool Calling Accuracy Evaluator & Benchmark Script
Scans benchmark_reports/ JSON files and computes aggregate tool accuracy % across LLM models.
"""
import os
import json

BENCHMARK_DIR = "benchmark_reports"

def evaluate_tool_calling_accuracy():
    if not os.path.exists(BENCHMARK_DIR):
        print(f"Directory '{BENCHMARK_DIR}' not found.")
        return

    model_metrics = {}

    for filename in sorted(os.listdir(BENCHMARK_DIR)):
        if not filename.endswith(".json"):
            continue

        filepath = os.path.join(BENCHMARK_DIR, filename)
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)

            llm_model = data.get("llm_model", "unknown_model")
            if llm_model not in model_metrics:
                model_metrics[llm_model] = {
                    "total_sessions": 0,
                    "total_tool_calls": 0,
                    "successful_tool_calls": 0,
                    "failed_tool_calls": 0,
                    "session_accuracies": []
                }

            model_metrics[llm_model]["total_sessions"] += 1

            # Check top-level tool_calling_metrics if present
            tool_meta = data.get("tool_calling_metrics", {})
            if tool_meta:
                t_calls = tool_meta.get("total_tool_calls", 0)
                s_calls = tool_meta.get("successful_tool_calls", 0)
                f_calls = tool_meta.get("failed_tool_calls", 0)
            else:
                # Parse turns if tool_calling_metrics not directly saved
                t_calls = 0
                s_calls = 0
                f_calls = 0
                for turn in data.get("turns", []):
                    pass

            # Scan full_conversation_history or turns for tool execution blocks
            context_history = data.get("full_conversation_history", [])
            turns_data = data.get("turns", []) or data.get("latency_performance_metrics", {}).get("turns", [])
            if not context_history and turns_data:
                for turn in turns_data:
                    context_history.extend(turn.get("llm_context_snapshot", []))

            sess_tools = 0
            sess_succ = 0
            sess_fail = 0

            for msg in context_history:
                if isinstance(msg, dict):
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        content = json.dumps(content)
                    
                    if "tool_result" in content or '"role": "tool"' in content or '"type": "tool_result"' in content:
                        sess_tools += 1
                        if '"status": "error"' in content or '"error"' in content:
                            sess_fail += 1
                        else:
                            sess_succ += 1

            total = t_calls if t_calls > 0 else sess_tools
            succ = s_calls if s_calls > 0 else sess_succ
            fail = f_calls if f_calls > 0 else sess_fail

            if total > 0:
                model_metrics[llm_model]["total_tool_calls"] += total
                model_metrics[llm_model]["successful_tool_calls"] += succ
                model_metrics[llm_model]["failed_tool_calls"] += fail
                acc = (succ / total) * 100.0
                model_metrics[llm_model]["session_accuracies"].append(acc)

        except Exception as e:
            print(f"Warning: Failed to parse '{filename}': {e}")

    print("\n======================= TOOL CALLING ACCURACY BENCHMARK =======================")
    print(f"{'LLM Model':<32s} {'Sessions':<10s} {'Tool Calls':<12s} {'Success':<10s} {'Accuracy %':<12s}")
    print("--------------------------------------------------------------------------------")

    for model, stats in model_metrics.items():
        tot_calls = stats["total_tool_calls"]
        succ_calls = stats["successful_tool_calls"]
        total_sess = stats["total_sessions"]
        if tot_calls > 0:
            avg_acc = (succ_calls / tot_calls) * 100.0
        else:
            avg_acc = 100.0

        print(f"{model:<32s} {total_sess:<10d} {tot_calls:<12d} {succ_calls:<10d} {avg_acc:.1f}%")

    print("================================================================================\n")

if __name__ == "__main__":
    evaluate_tool_calling_accuracy()
