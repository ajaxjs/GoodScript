# main.py
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import uvicorn
from fastapi import WebSocket

from config import HOST, PORT, INDEX_HTML_PATH, get_timestamp
from websocket_handler import handle_websocket



app = FastAPI(title="CosyVoice 双向流式 TTS 服务")


@app.get("/")
async def home():
    """返回前端页面"""
    with open(INDEX_HTML_PATH, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await handle_websocket(websocket)


if __name__ == "__main__":
    uvicorn.run("main:app", host=HOST, port=PORT, reload=True)