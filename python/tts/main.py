# main.py
import asyncio
import json
import os
from datetime import datetime
from queue import Queue

import dashscope
from dashscope.audio.tts_v2 import SpeechSynthesizer, ResultCallback, AudioFormat
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import pyaudio

# ====================== 配置 ======================
dashscope.api_key = os.environ.get('DASHSCOPE_API_KEY')
dashscope.base_websocket_api_url = 'wss://dashscope.aliyuncs.com/api-ws/v1/inference'

if not dashscope.api_key:
    raise ValueError("请设置环境变量 DASHSCOPE_API_KEY，确保 API Key 已正确加载")

MODEL = "cosyvoice-v3-flash"
VOICE = "longanyang"
AUDIO_FORMAT = AudioFormat.PCM_22050HZ_MONO_16BIT

TIMEOUT_SECONDS = 20   # 比 23 秒提前一点，留缓冲

def get_timestamp() -> str:
    return datetime.now().strftime("[%Y-%m-%d %H:%M:%S.%f]")


# ====================== TTS 回调 ======================
class TTSStreamCallback(ResultCallback):
    def __init__(self, audio_queue: Queue):
        super().__init__()
        self.audio_queue = audio_queue
        self._player = None
        self._stream = None

    def on_open(self):
        print(get_timestamp(), "TTS 连接建立")
        self._player = pyaudio.PyAudio()
        self._stream = self._player.open(
            format=pyaudio.paInt16, channels=1, rate=22050, output=True
        )

    def on_data(self, data: bytes):
        print(get_timestamp(), f"TTS 音频 chunk 大小 = {len(data)} bytes")
        if self._stream:
            self._stream.write(data)
        self.audio_queue.put(data)

    def on_complete(self):
        print(get_timestamp(), "TTS 合成完成")

    def on_error(self, message: str):
        print(get_timestamp(), f"TTS 错误: {message}")

    def on_close(self):
        print(get_timestamp(), "TTS 连接关闭")
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        if self._player:
            self._player.terminate()

    def on_event(self, message):
        pass


# ====================== FastAPI ======================
app = FastAPI(title="CosyVoice 双向流式 TTS 服务")


@app.get("/")
async def home():
    with open("./index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.websocket("/tts")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print(get_timestamp(), "客户端已连接 /tts")

    audio_queue: Queue = Queue()
    
    synthesizer = None          # 当前活跃的 TTS 会话
    timeout_task = None
    forward_task = None
    hb_task = None

    def reset_timeout():
        """重置20秒超时计时器，超时后自动结束当前任务并销毁 synthesizer"""
        nonlocal timeout_task, synthesizer

        if timeout_task and not timeout_task.done():
            timeout_task.cancel()

        async def timeout_handler():
            nonlocal synthesizer
            await asyncio.sleep(TIMEOUT_SECONDS)
            
            print(get_timestamp(), f"超过 {TIMEOUT_SECONDS} 秒未收到新文本，自动结束当前 TTS 任务")
            
            if synthesizer:
                try:
                    synthesizer.streaming_complete()
                    print(get_timestamp(), "streaming_complete 已执行")
                except Exception as e:
                    print(get_timestamp(), f"streaming_complete 异常: {e}")
                
                # 关键：任务结束后立即销毁实例，下次必须重新创建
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
            if not text:
                continue

            print(get_timestamp(), f"收到文本 chunk（{len(text)} 字符），准备 streaming_call")

            # 如果当前没有有效的 synthesizer，则重新创建一个（核心修复）
            if synthesizer is None:
                print(get_timestamp(), "创建新的 SpeechSynthesizer（重新建立 CosyVoice 连接）")
                callback = TTSStreamCallback(audio_queue)
                synthesizer = SpeechSynthesizer(
                    model=MODEL,
                    voice=VOICE,
                    format=AUDIO_FORMAT,
                    callback=callback,
                )

            # 发送文本到 CosyVoice
            synthesizer.streaming_call(text)

            # 重置超时计时器
            reset_timeout()

    except WebSocketDisconnect:
        print(get_timestamp(), "客户端断开连接")
    except Exception as e:
        print(get_timestamp(), f"WebSocket 异常: {e}")
    finally:
        # 最终清理
        if timeout_task and not timeout_task.done():
            timeout_task.cancel()

        if forward_task:
            forward_task.cancel()
        if hb_task:
            hb_task.cancel()

        if synthesizer:
            try:
                print(get_timestamp(), "最终调用 streaming_complete")
                synthesizer.streaming_complete()
            except Exception as e:
                print(get_timestamp(), f"最终 streaming_complete 异常: {e}")
            synthesizer = None

        print(get_timestamp(), "WebSocket 会话已完全清理")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)