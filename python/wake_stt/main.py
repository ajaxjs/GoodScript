# ====================== main.py (完整更新版：已集成 openWakeWord + Fun-ASR STT) ======================
import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from queue import Queue

import dashscope
import numpy as np
import pyaudio
import sounddevice as sd
from dashscope.audio.asr import Recognition, RecognitionCallback, RecognitionResult
from dashscope.audio.tts_v2 import SpeechSynthesizer, ResultCallback, AudioFormat
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import openwakeword
from openwakeword.model import Model
from typing import Optional, Dict, Callable

# ====================== 配置 ======================
dashscope.api_key = os.environ.get('DASHSCOPE_API_KEY')
dashscope.base_websocket_api_url = 'wss://dashscope.aliyuncs.com/api-ws/v1/inference'

if not dashscope.api_key:
    raise ValueError("请设置环境变量 DASHSCOPE_API_KEY，确保 API Key 已正确加载")

MODEL = "cosyvoice-v3-flash"
VOICE = "longanyang"
AUDIO_FORMAT = AudioFormat.PCM_22050HZ_MONO_16BIT

TIMEOUT_SECONDS = 20

def get_timestamp() -> str:
    return datetime.now().strftime("[%Y-%m-%d %H:%M:%S.%f]")

# ====================== 全局变量（STT + WS 广播） ======================
active_websockets: list[WebSocket] = []
stt_queue: Queue = Queue()          # STT 识别结果 → WS 转发队列
asr_lock = threading.Lock()
stop_asr_event = threading.Event()

current_recognition = None
current_stream = None
current_mic = None

# ====================== TTS 回调（保持不变） ======================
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

# ====================== Fun-ASR 回调 ======================
class ASRCallback(RecognitionCallback):
    def on_open(self) -> None:
        print(get_timestamp(), "Fun-ASR 连接建立")

    def on_close(self) -> None:
        print(get_timestamp(), "Fun-ASR 连接关闭")

    def on_complete(self) -> None:
        print(get_timestamp(), "Fun-ASR 识别完成")

    def on_error(self, message) -> None:
        print(get_timestamp(), f"Fun-ASR 错误: {message}")

    def on_event(self, result: RecognitionResult) -> None:
        sentence = result.get_sentence()
        if 'text' in sentence:
            text = sentence['text']
            is_final = RecognitionResult.is_sentence_end(sentence)
            print(get_timestamp(), f"ASR 识别 → {text} (final: {is_final})")

            # 实时推送给 Web 前端
            stt_queue.put({
                "type": "stt_result",
                "text": text,
                "is_final": is_final,
                "timestamp": datetime.now().isoformat()
            })

            # 句子结束（VAD 断句）后自动停止本次识别
            if is_final:
                print(get_timestamp(), "句子结束 → 停止当前 ASR 会话")
                stop_asr_event.set()

# ====================== Fun-ASR 启动函数（唤醒后调用） ======================
def start_asr_session():
    current_recognition = None
    current_stream = None
    current_mic = None
    
    with asr_lock:
        if stop_asr_event.is_set() or current_recognition is not None:
            print(get_timestamp(), "ASR 已在运行，忽略本次唤醒")
            return

        print(get_timestamp(), "🚀 唤醒成功 → 启动 Fun-ASR 实时麦克风识别")
        stop_asr_event.clear()

        callback = ASRCallback()
        current_recognition = Recognition(
            model='fun-asr-realtime',
            format='pcm',
            sample_rate=16000,
            semantic_punctuation_enabled=False,   # VAD 断句，更适合对话
            max_sentence_silence=2000,            # 静音2秒视为句子结束
            callback=callback
        )
        current_recognition.start()

        # 打开麦克风
        current_mic = pyaudio.PyAudio()
        current_stream = current_mic.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=16000,
            input=True,
            frames_per_buffer=3200
        )

        # === 关键修复：把读取循环定义成真正的嵌套函数 ===
        def asr_reading_loop():
            nonlocal current_recognition, current_stream, current_mic
            try:
                while not stop_asr_event.is_set():
                    if current_stream is None:
                        break
                    try:
                        data = current_stream.read(3200, exception_on_overflow=False)
                        if current_recognition:
                            current_recognition.send_audio_frame(data)
                    except Exception as e:
                        print(get_timestamp(), f"ASR 读取音频异常: {e}")
                        break
            except Exception as e:
                print(get_timestamp(), f"ASR 阅读循环异常: {e}")
            finally:
                print(get_timestamp(), "ASR 会话清理完成")
                # 清理资源
                if current_recognition:
                    try:
                        current_recognition.stop()
                    except Exception as e:
                        print(get_timestamp(), f"ASR stop 异常: {e}")
                    current_recognition = None

                if current_stream:
                    try:
                        current_stream.stop_stream()
                        current_stream.close()
                    except Exception as e:
                        print(get_timestamp(), f"stream close 异常: {e}")
                    current_stream = None

                if current_mic:
                    try:
                        current_mic.terminate()
                    except Exception as e:
                        print(get_timestamp(), f"mic terminate 异常: {e}")
                    current_mic = None

                stop_asr_event.clear()

        # 启动后台线程
        threading.Thread(target=asr_reading_loop, daemon=True, name="ASR_Reading").start()

# ====================== openWakeWord 工具类（已封装，方便复用） ======================
class WakeWordDetector:
    def __init__(
        self,
        wakeword_models: Optional[list] = None,   # 传入 [] 表示加载所有预训练模型
        threshold: float = 0.65,
        cooldown_seconds: float = 2.0,
        sample_rate: int = 16000,
        chunk_size: int = 1280,
        on_wake: Optional[Callable[[str, float], None]] = None
    ):
        openwakeword.utils.download_models()

        # 关键修复：避免传入 None
        if wakeword_models is None:
            wakeword_models = []   # 空列表 = 加载所有预训练模型（推荐测试）

        self.model = Model(
            wakeword_models=wakeword_models,   # 这里永远不会是 None
            inference_framework="tflite"
        )

        self.threshold = threshold
        self.cooldown_seconds = cooldown_seconds
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.on_wake = on_wake
        self.last_trigger_time: Dict[str, float] = {}
        self.is_running = False

        print(get_timestamp(), "✅ WakeWordDetector 初始化完成")
        if wakeword_models:
            print(f"   已加载 {len(wakeword_models)} 个自定义模型")
        else:
            print("   已加载所有预训练模型（推荐用于测试）")

    def _should_trigger(self, wakeword: str) -> bool:
        now = time.time()
        last = self.last_trigger_time.get(wakeword, 0)
        if now - last >= self.cooldown_seconds:
            self.last_trigger_time[wakeword] = now
            return True
        return False

    def detect_loop(self):
        if self.is_running:
            return
        self.is_running = True
        print(get_timestamp(), f"🎤 openWakeWord 正在持续监听唤醒词 (阈值: {self.threshold})")
        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype='int16',
                blocksize=self.chunk_size
            ) as stream:
                while self.is_running:
                    audio_chunk, _ = stream.read(self.chunk_size)
                    audio_data = np.frombuffer(audio_chunk, dtype=np.int16).flatten()
                    prediction: Dict[str, float] = self.model.predict(audio_data)
                    if not prediction:
                        continue
                    best_wakeword = max(prediction, key=prediction.get)
                    best_score = prediction[best_wakeword]
                    if best_score > self.threshold and self._should_trigger(best_wakeword):
                        print(get_timestamp(), f"🚀 检测到唤醒词: 【{best_wakeword}】 分数: {best_score:.4f}")
                        if self.on_wake:
                            self.on_wake(best_wakeword, best_score)
        except KeyboardInterrupt:
            print(get_timestamp(), "⏹️ WakeWordDetector 已手动停止")
        except Exception as e:
            print(get_timestamp(), f"❌ WakeWordDetector 异常: {e}")
        finally:
            self.is_running = False

    def stop(self):
        self.is_running = False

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

# ====================== WakeWordDetector 启动函数（后台线程） ======================
def run_wake_detector():
    detector = WakeWordDetector(
        wakeword_models=[],          # 明确传入空列表，加载所有预训练模型
        threshold=0.65, 
        cooldown_seconds=2.0
    )
    
    def wake_callback(wakeword: str, score: float):
        print(get_timestamp(), f"🎯 唤醒词触发: {wakeword} (score={score:.4f})")
        start_asr_session()   # 启动 Fun-ASR
    
    detector.on_wake = wake_callback
    detector.detect_loop()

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

@app.websocket("/ws")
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

            if synthesizer is None:
                print(get_timestamp(), "创建新的 SpeechSynthesizer")
                callback = TTSStreamCallback(audio_queue)
                synthesizer = SpeechSynthesizer(
                    model=MODEL,
                    voice=VOICE,
                    format=AUDIO_FORMAT,
                    callback=callback,
                )

            synthesizer.streaming_call(text)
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

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8002, reload=True)