
import json
import re
from types import SimpleNamespace

class InferenceUtils:
    
    @staticmethod
    async def execute_tool( tool_call: dict, tools_registery: dict):
        name = tool_call["name"]
        arguments = tool_call["arguments"]
        if name not in tools_registery :
            raise ValueError("Tool is not registered")
        if name == "get_available_services":
            func = tools_registery[name]
        return await func(**arguments)
    

    @staticmethod
    def parse_tool_calls(text: str):
        matches = re.findall(
            r"<tool_call>\s*(.*?)\s*</tool_call>",
            text,
            re.DOTALL
        )

        if not matches:
            return None
        
        if "<tool_call>" not in text:
            raise ValueError("Incomplete tool call")

        calls = []
        for callJson in matches:
            call = json.loads(callJson)
            if isinstance(call, dict):
                calls.append(call)
        if len(calls) == 0:
            raise ValueError("Invalid Tool calls") 
        
        return calls
    
    @staticmethod
    def extract_assisitant_text_from_call_response(text:str):
        assistant_text = re.sub(
        r"<tool_call>.*?</tool_call>",
        "",
        text,
        flags=re.DOTALL
    ).strip()
        return assistant_text
    

    @staticmethod
    def extract_fed_ai_response(line:str):
        usage = None
        tool_calls = []
        content = ""
        choices = []
        try:
            if line.endswith("[DONE]"):
                return SimpleNamespace(
                    done = True
                )
            if line.startswith("data"):
                line = line[5:]
            data = json.loads(line) 
            
            if data.get("usage") is not None:
                usage = data["usage"]
            
            if data.get("choices") or []:
                choice = data["choices"][0]
                if choice:
                    delta = choice.get("delta") or {}
                    content = delta.get("content") or None
                    
                    for tool_delta in delta.get("tool_calls") or []:
                        if tool_delta.get("function") or None:
                            func = tool_delta["function"]
                            if func:
                                if func.get("name"):
                                    tool_calls.append( {
                                            "name": func["name"],
                                            "arguments": func.get("arguments") or {},
                                    })

            return SimpleNamespace(
                usage = usage,
                done =False,
                tool_calls = tool_calls,
                content = content
            )

        except json.JSONDecodeError as e:
            raise RuntimeError(e.msg)
            
