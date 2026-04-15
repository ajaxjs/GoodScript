# websocket_handler.py
import asyncio
import json
from datetime import datetime
from queue import Queue
from fastapi import WebSocket, WebSocketDisconnect

from tts_manager import TTSManager
from config import get_timestamp   # 如果你把 get_timestamp 也移到 config，可以调整


async def handle_websocket(websocket: WebSocket):
    await websocket.accept()
    print(get_timestamp(), "客户端已连接 /ws")

    audio_queue: Queue = Queue()
    tts_manager = TTSManager(audio_queue)
    forward_task = None
    hb_task = None

    async def forward_audio():
        try:
            while True:
                if not audio_queue.empty():
                    data = audio_queue.get_nowait()
                    try:
                        await websocket.send_bytes(data)
                    except Exception:
                        break
                await asyncio.sleep(0.005)
        except asyncio.CancelledError:
            pass

    async def heartbeat():
        try:
            while True:
                await asyncio.sleep(25)
                await websocket.send_json({"type": "heartbeat", "ts": datetime.now().isoformat()})
        except asyncio.CancelledError:
            pass

    forward_task = asyncio.create_task(forward_audio())
    hb_task = asyncio.create_task(heartbeat())

    try:
        while True:
            message = await websocket.receive_text()

            # 忽略心跳
            try:
                data = json.loads(message)
                if data.get("type") == "heartbeat":
                    continue
            except json.JSONDecodeError:
                pass

            text = message.strip()
            if text:
                tts_manager.send_text(text)
                await tts_manager.reset_timeout()

    except WebSocketDisconnect:
        print(get_timestamp(), "客户端断开连接")
    except Exception as e:
        print(get_timestamp(), f"WebSocket 异常: {e}")
    finally:
        tts_manager.close()
        if forward_task:
            forward_task.cancel()
        if hb_task:
            hb_task.cancel()
        print(get_timestamp(), "WebSocket 会话已完全清理")