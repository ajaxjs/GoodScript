import openwakeword
import sounddevice as sd
import numpy as np
import time
from openwakeword.model import Model
from typing import Optional, Dict, Callable
from config import get_timestamp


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
        # 下载所有预训练模型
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


# ====================== WakeWordDetector 启动函数（后台线程） ======================
def run_wake_detector():
    detector = WakeWordDetector(
        wakeword_models=[],          # 明确传入空列表，加载所有预训练模型
        threshold=0.65, 
        cooldown_seconds=2.0
    )
    
    def wake_callback(wakeword: str, score: float):
        print(get_timestamp(), f"🎯 唤醒词触发: {wakeword} (score={score:.4f})")
        from stt_service import start_asr_session  # 延迟导入以避免循环依赖
        start_asr_session()   # 启动 Fun-ASR
    
    detector.on_wake = wake_callback
    detector.detect_loop()