import asyncio
import json
from queue import Queue
from datetime import datetime
from fastapi import WebSocket, WebSocketDisconnect
from config import TIMEOUT_SECONDS, get_timestamp
from stt_service import stt_queue, active_websockets
from tts_service import TTSStreamCallback


# ====================== STT 结果转发任务（异步推送给前端） ======================
async def forward_stt():
    try:
        while True:
            if not stt_queue.empty():
                data = stt_queue.get_nowait()
                for ws in list(active_websockets):
                    try:
                        await ws.send_json(data)
                    except Exception:
                        pass
            await asyncio.sleep(0.005)
    except asyncio.CancelledError:
        pass


async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_websockets.append(websocket)
    print(get_timestamp(), "客户端已连接 /ws")

    audio_queue: Queue = Queue()
    synthesizer = None
    timeout_task = None
    forward_task = None
    hb_task = None

    def reset_timeout():
        nonlocal timeout_task, synthesizer
        if timeout_task and not timeout_task.done():
            timeout_task.cancel()
        async def timeout_handler():
            nonlocal synthesizer
            await asyncio.sleep(TIMEOUT_SECONDS)
            print(get_timestamp(), f"超过 {TIMEOUT_SECONDS} 秒未收到新文本，自动结束 TTS")
            if synthesizer:
                try:
                    synthesizer.streaming_complete()
                except Exception as e:
                    print(get_timestamp(), f"streaming_complete 异常: {e}")
                synthesizer = None
        timeout_task = asyncio.create_task(timeout_handler())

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

    # 初始化 SpeechSynthesizer
    callback = TTSStreamCallback(audio_queue)
    from dashscope.audio.tts_v2 import SpeechSynthesizer
    from config import COSYVOICE_MODEL, VOICE, AUDIO_FORMAT
    synthesizer = SpeechSynthesizer(
        model=COSYVOICE_MODEL,
        voice=VOICE,
        format=AUDIO_FORMAT,
        callback=callback,
    )
    print(get_timestamp(), "SpeechSynthesizer 初始化完成")

    forward_task = asyncio.create_task(forward_audio())
    hb_task = asyncio.create_task(heartbeat())

    try:
        while True:
            message = await websocket.receive_text()
            try:
                data = json.loads(message)
                if data.get("type") == "heartbeat":
                    continue
            except json.JSONDecodeError:
                pass

            text = message.strip()
            if not text:
                continue

            print(get_timestamp(), f"收到文本 chunk（{len(text)} 字符）")

            # 确保 synthesizer 存在
            if synthesizer is None:
                print(get_timestamp(), "重新初始化 SpeechSynthesizer")
                callback = TTSStreamCallback(audio_queue)
                synthesizer = SpeechSynthesizer(
                    model=COSYVOICE_MODEL,
                    voice=VOICE,
                    format=AUDIO_FORMAT,
                    callback=callback,
                )

            # 流式调用 TTS
            synthesizer.streaming_call(text)
            # 重置超时计时器
            reset_timeout()

    except WebSocketDisconnect:
        print(get_timestamp(), "客户端断开连接")
    except Exception as e:
        print(get_timestamp(), f"WebSocket 异常: {e}")
    finally:
        if timeout_task and not timeout_task.done():
            timeout_task.cancel()
        if forward_task:
            forward_task.cancel()
        if hb_task:
            hb_task.cancel()
        if synthesizer:
            try:
                synthesizer.streaming_complete()
            except:
                pass
            synthesizer = None
        if websocket in active_websockets:
            active_websockets.remove(websocket)
        print(get_timestamp(), "WebSocket 会话清理完成")