import sys
import json
import time
import numpy as np
import sounddevice as sd
from openwakeword.model import Model
import openwakeword.utils
import argparse

parser = argparse.ArgumentParser(description="唤醒词监听服务")
parser.add_argument(
    "--wakewords", type=str, required=True, help="唤醒词，多个用逗号分隔"
)
args = parser.parse_args()

# ====================== 配置 ======================
SAMPLE_RATE = 16000
BLOCK_SIZE = 1280  # openwakeword 推荐 80ms
VAD_THRESHOLD = 0.5
WAKEWORD_THRESHOLD = 0.6

# 新增：防重复触发配置
COOLDOWN_SECONDS = 3.0  # 唤醒后冷却时间（秒），推荐 2.5~4 秒
DEBOUNCE_THRESHOLD = 0.3  # 分数低于此值时，才允许下一次触发（防止卡在高分状态）

# ====================== 初始化 ======================
# print("正在加载 openwakeword 模型...", file=sys.stderr)
print(
    json.dumps({"type": "status", "status": "loading", "message": "正在加载模型..."}),
    flush=True,
)

# 下载模型
openwakeword.utils.download_models()

# 唤醒词列表
wakewords = [x.strip() for x in args.wakewords.split(",")]
print("wakewords:", wakewords)
# 加载模型
model = Model(
    wakeword_models=wakewords,  # 加载所有预训练模型
    vad_threshold=VAD_THRESHOLD,
    inference_framework="onnx",
)

# print(
#     f"✅ 模型加载完成 | VAD阈值: {VAD_THRESHOLD} | 唤醒阈值: {WAKEWORD_THRESHOLD} | 冷却时间: {COOLDOWN_SECONDS}s",
#     file=sys.stderr,
# )
print(
    json.dumps(
        {
            "type": "status",
            "status": "ready",
            "message": "唤醒词监听服务已启动",
        }
    ),
    flush=True,
)

# ====================== 状态变量 ======================
last_wake_time = 0.0
detected_flag = False  # 是否处于“已唤醒”状态
speaking_flag = False  # 是否正在说话


# ====================== 音频回调 ======================
def audio_callback(indata: np.ndarray, frames: int, time_info, status):
    global last_wake_time, detected_flag, speaking_flag

    if status:
        print(json.dumps({"type": "error", "message": str(status)}), flush=True)
        return

    audio_data = (indata.flatten() * 32768).astype(np.int16)

    # 模型预测
    prediction = model.predict(audio_data)

    current_time = time.time()

    # 检测语音活动（VAD）
    if hasattr(model, "vad"):
        # 获取最近 VAD 预测分数（与 model.predict 中相同的逻辑，取过去 0.4-0.56 秒的最大分数）
        vad_frames = list(model.vad.prediction_buffer)[-7:-4]
        vad_max_score = np.max(vad_frames) if len(vad_frames) > 0 else 0

        # 判断是否正在说话
        if vad_max_score >= VAD_THRESHOLD and not speaking_flag:
            # 开始说话
            speaking_flag = True
            # print('speaking')
            print(
                json.dumps(
                    {
                        "type": "status",
                        "status": "speaking",
                        "message": "正在说话",
                    }
                )
            )
        elif vad_max_score < VAD_THRESHOLD and speaking_flag:
            # 说话结束
            speaking_flag = False
            print(
                json.dumps(
                    {
                        "type": "status",
                        "status": "silence",
                        "message": "说话结束",
                    }
                )
            )

    for wakeword_name, score in prediction.items():
        if score > WAKEWORD_THRESHOLD:
            # 冷却时间内直接忽略
            if current_time - last_wake_time < COOLDOWN_SECONDS:
                continue

            # 如果已经触发过，需要分数明显下降后才能再次触发（双保险）
            if detected_flag and score > DEBOUNCE_THRESHOLD:
                continue

            # 触发唤醒
            detected_flag = True
            last_wake_time = current_time

            event = {
                "type": "status",
                "status": "detected",
                "wakeword": wakeword_name,
                "score": float(score),
                "timestamp": current_time,
                "message": f"唤醒词检测到: {wakeword_name} (score: {score:.3f})",
            }
            print(json.dumps(event), flush=True)

            # 可选：打印到 stderr 方便调试
            # print(
            #     f"🔊 唤醒词检测到: {wakeword_name} (score: {score:.3f})",
            #     file=sys.stderr,
            # )

        else:
            # 分数下降到低值时，重置状态，允许下一次触发
            if detected_flag and score < DEBOUNCE_THRESHOLD:
                detected_flag = False


# ====================== 主循环 ======================
if __name__ == "__main__":
    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=BLOCK_SIZE,
            callback=audio_callback,
        ):
            print(
                json.dumps(
                    {
                        "type": "status",
                        "status": "listening",
                        "message": "麦克风监听已启动",
                    }
                ),
                flush=True,
            )
            # print(f"🎤 冷却时间设置为 {COOLDOWN_SECONDS} 秒", file=sys.stderr)

            while True:
                sd.sleep(1000)

    except KeyboardInterrupt:
        print(
            json.dumps(
                {"type": "status", "status": "stopped", "message": "服务已停止"}
            ),
            flush=True,
        )
    except Exception as e:
        print(json.dumps({"type": "error", "message": str(e)}), flush=True)
        sys.exit(1)
