# tts_callback.py
from datetime import datetime
from queue import Queue
import pyaudio
from dashscope.audio.tts_v2 import ResultCallback
from config import get_timestamp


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