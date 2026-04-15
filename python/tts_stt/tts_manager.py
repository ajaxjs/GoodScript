# tts_manager.py
from datetime import datetime
import asyncio
from queue import Queue
from dashscope.audio.tts_v2 import SpeechSynthesizer
from config import MODEL, VOICE, AUDIO_FORMAT
from tts_callback import TTSStreamCallback


from config import get_timestamp


class TTSManager:
    def __init__(self, audio_queue: Queue):
        self.audio_queue = audio_queue
        self.synthesizer = None
        self.timeout_task = None
        self.TIMEOUT_SECONDS = 20

    def create_synthesizer(self):
        """创建新的 SpeechSynthesizer 实例"""
        if self.synthesizer is not None:
            self.close()

        print(get_timestamp(), "创建新的 SpeechSynthesizer（重新建立 CosyVoice 连接）")
        callback = TTSStreamCallback(self.audio_queue)
        
        # 注意：AudioFormat 需要从字符串转为枚举
        from dashscope.audio.tts_v2 import AudioFormat
        fmt = getattr(AudioFormat, AUDIO_FORMAT)

        self.synthesizer = SpeechSynthesizer(
            model=MODEL,
            voice=VOICE,
            format=fmt,
            callback=callback,
        )
        return self.synthesizer

    async def reset_timeout(self):
        """重置超时计时器"""
        if self.timeout_task and not self.timeout_task.done():
            self.timeout_task.cancel()

        async def timeout_handler():
            await asyncio.sleep(self.TIMEOUT_SECONDS)
            print(get_timestamp(), f"超过 {self.TIMEOUT_SECONDS} 秒未收到新文本，自动结束当前 TTS 任务")
            
            if self.synthesizer:
                try:
                    self.synthesizer.streaming_complete()
                    print(get_timestamp(), "streaming_complete 已执行")
                except Exception as e:
                    print(get_timestamp(), f"streaming_complete 异常: {e}")
                
                self.synthesizer = None   # 重要：销毁实例

        self.timeout_task = asyncio.create_task(timeout_handler())

    def send_text(self, text: str):
        """发送文本到 CosyVoice"""
        if not text.strip():
            return False

        if self.synthesizer is None:
            self.create_synthesizer()

        print(get_timestamp(), f"发送文本 chunk（{len(text)} 字符）")
        self.synthesizer.streaming_call(text)
        return True

    def close(self):
        """清理当前 TTS 会话"""
        if self.synthesizer:
            try:
                self.synthesizer.streaming_complete()
            except Exception as e:
                print(get_timestamp(), f"关闭时 streaming_complete 异常: {e}")
            self.synthesizer = None

        if self.timeout_task and not self.timeout_task.done():
            self.timeout_task.cancel()