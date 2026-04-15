import os
from dotenv import load_dotenv
import dashscope
from dashscope.audio.tts_v2 import AudioFormat


# ====================== 配置 ======================
load_dotenv()  # 加载 .env 文件
dashscope.api_key = os.environ.get('DASHSCOPE_API_KEY')
dashscope.base_websocket_api_url = 'wss://dashscope.aliyuncs.com/api-ws/v1/inference'

if not dashscope.api_key:
    raise ValueError("请设置环境变量 DASHSCOPE_API_KEY，确保 API Key 已正确加载")

# ====================== 模型 ======================
COSYVOICE_MODEL = "cosyvoice-v3-flash"
VOICE = "longanyang"
AUDIO_FORMAT = AudioFormat.PCM_22050HZ_MONO_16BIT

TIMEOUT_SECONDS = 20


from datetime import datetime

def get_timestamp() -> str:
    return datetime.now().strftime("[%Y-%m-%d %H:%M:%S.%f]")