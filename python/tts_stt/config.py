# config.py
import os
from datetime import datetime

# DashScope 配置
DASHSCOPE_API_KEY = os.environ.get('DASHSCOPE_API_KEY')
BASE_WEBSOCKET_URL = 'wss://dashscope.aliyuncs.com/api-ws/v1/inference'

# CosyVoice 参数
MODEL = "cosyvoice-v3-flash"
VOICE = "longanyang"
AUDIO_FORMAT = "PCM_22050HZ_MONO_16BIT"   # 字符串形式，便于后续使用

# 服务配置
TIMEOUT_SECONDS = 20          # 超时自动结束任务（比23秒提前）
HOST = "0.0.0.0"
PORT = 8000

# 路径
INDEX_HTML_PATH = "./index.html"

# 时间戳
def get_timestamp() -> str:
    return datetime.now().strftime("[%Y-%m-%d %H:%M:%S.%f]")