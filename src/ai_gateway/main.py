from fastapi import FastAPI
from ai_gateway.services.inference_service import InferenceService
from ai_gateway.services.mode import ChatMode, InferenceMode
from fastapi.responses import StreamingResponse
import logging

inf = None 
app = FastAPI()

logging.basicConfig(level=logging.DEBUG)
logging.getLogger("httpx").setLevel(logging.DEBUG)
logging.getLogger("httpcore").setLevel(logging.DEBUG)

@app.get("/inference/start")
def inference():
    global inf
    if inf is None :
        inf = InferenceService(InferenceMode.REMOTE, "Qwen/Qwen2.5-0.5B-Instruct")
    return {"code":200, "inference":"Started"}


@app.get("/inference/modes")
def get_modes():
    return {"code":200, "modes":[{"name":mode.name, "value":mode.value} for mode in ChatMode]}


@app.get("/send/{chat_id}/{messages}")
async def send(chat_id:str, messages:str):
    global inf
    return StreamingResponse(inf.new_message(int(chat_id), messages), media_type="text/plain")

@app.get("/chat/new/{mode}")
async def new(mode:int):
    global inf
    result = await inf.new_chat(ChatMode(mode))
    return {"code":200, "inference":result}


@app.post("/cancel/{chat_id}/")
async def cancel(chatId:str):
    global inf
    result = await inf.stop_generation(chatId)
    return {"code":200, "inference":result}


@app.post("/inference/change_mode/{mode}")
async def changeInferenceMode(mode:int):
    global inf
    result = await inf.stop_generation(chatId)
    return {"code":200, "inference":result}