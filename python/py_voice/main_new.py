# ====================== main.py (拆分版本) ======================
import asyncio
import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from config import get_timestamp
from wake_word_detector import run_wake_detector
from websocket_handler import forward_stt
import stt_service  # 导入以初始化全局变量


# ====================== FastAPI Lifespan（启动/关闭管理） ======================
@asynccontextmanager
async def lifespan(app: FastAPI):
    print(get_timestamp(), "服务启动 → 初始化 openWakeWord + STT 转发任务...")
    
    # 1. 启动 openWakeWord（后台线程，永不阻塞 FastAPI）
    wake_thread = threading.Thread(target=run_wake_detector, daemon=True)
    wake_thread.start()
    
    # 2. 启动 STT 结果转发任务
    stt_forward_task = asyncio.create_task(forward_stt())
    
    yield
    
    # 关闭清理
    stt_forward_task.cancel()
    try:
        await stt_forward_task
    except asyncio.CancelledError:
        pass
    print(get_timestamp(), "服务已完全关闭")


# ====================== FastAPI ======================
app = FastAPI(title="CosyVoice TTS + Fun-ASR STT 语音交互服务", lifespan=lifespan)

@app.get("/")
async def home():
    with open("./index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

from websocket_handler import websocket_endpoint
app.websocket("/ws")(websocket_endpoint)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8002, reload=True)