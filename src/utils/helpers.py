from typing import Any, Dict

def extract_args(params_or_arg: Any, **kwargs) -> Dict[str, Any]:
    """
    Safely extracts argument dictionary from Pipecat FunctionCallParams, dict, or kwargs.
    Fixes 'FunctionCallParams is not JSON serializable' error in Pipecat tool execution.
    """
    if hasattr(params_or_arg, "arguments") and isinstance(params_or_arg.arguments, dict):
        return params_or_arg.arguments
    if isinstance(params_or_arg, dict):
        return params_or_arg
    if isinstance(params_or_arg, str):
        return {
            "query": params_or_arg,
            "city": params_or_arg,
            "topic": params_or_arg,
            "expression": params_or_arg,
            "flight_iata": params_or_arg
        }
    return kwargs
