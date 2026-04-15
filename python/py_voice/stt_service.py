import threading
import pyaudio
from queue import Queue
from dashscope.audio.asr import Recognition, RecognitionCallback, RecognitionResult
from config import get_timestamp
from typing import Optional


# ====================== 全局变量（STT + WS 广播） ======================
active_websockets: list = []
stt_queue: Queue = Queue()          # STT 识别结果 → WS 转发队列
asr_lock = threading.Lock()
stop_asr_event = threading.Event()

current_recognition = None
current_stream = None
current_mic = None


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
            from datetime import datetime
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
    global current_recognition, current_stream, current_mic
    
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
            # 使用全局变量
            global current_recognition, current_stream, current_mic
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
                # 清理全局变量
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