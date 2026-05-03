import 'dotenv/config'
import TtsTask from './TtsTask.ts'
import AsrTask from './AsrTask.ts'
import OpenWake from './wake/OpenWake.ts'
import { alexaAgent } from '../ai/agents/Alexa.ts'
import { jarvisAgent } from '../ai/agents/Jarvis.ts'

//import mitt from 'mitt'

export default class ChatVoice {
  tts: TtsTask = new TtsTask()
  asr: AsrTask = new AsrTask()
  wake: OpenWake = new OpenWake()
  constructor() {
    // 初始化唤醒
    console.log('🧡 正在启动唤醒服务...')
    this.wake.start()
    this.wake.on('detected', (event) => {
      this.handleWakeup(event)
    })
    this.wake.on('speaking', (event) => {
      console.log('正在说话', event)
    })
    this.wake.on('silence', (event) => {
      console.log('已静音', event)
    })
  }
  say(text: string) {
    if (!this.tts?.taskStarted) {
      //this.tts = new TtsTask()
      //this.tts.sendRunTask()
    }
    this.tts.send(text)
  }
  // 处理唤醒事件
  private handleWakeup(event) {
    // 唤醒后，启动识别任务（按唤醒词启动不同的模型）
    console.log('唤醒：', event.wakeword)
    this.asr.start()
    this.asr.on('task-started', () => {
      console.log('✅ 开始说话')
    })
    this.asr.on('result-generated', (result) => {
      if (result.output.sentence.sentence_end) {
        console.log('最终结果：', result.output.sentence.text)
        this.handleAgent(event.wakeword, result.output.sentence.text)
      } else {
        console.log('流式识别：', result.output.sentence.text)
      }
    })
  }
  private async handleAgent(name: string, text: string) {
    console.log(`--发送给：${name}`, text)
    const Agent = name === 'alexa' ? alexaAgent : jarvisAgent
    const { textStream } = await Agent.stream({ prompt: text })
    for await (const chunk of textStream) {
      //process.stdout.write(chunk)
      this.tts.say(chunk)
    }
  }
}
