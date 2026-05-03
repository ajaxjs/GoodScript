import WebSocket from 'ws'
import Decibri from 'decibri'
import { randomBytes } from 'crypto'

export default class AsrTask extends WebSocket {
  mic: Decibri | null = null
  taskId: string = ''
  sendingRunStart: boolean = false
  sendingFinishTask: boolean = false
  constructor() {
    super('wss://dashscope.aliyuncs.com/api-ws/v1/inference/', {
      headers: {
        Authorization: `bearer ${process.env.DASHSCOPE_API_KEY}`
      }
    })
    this.on('message', (message: Buffer, isBinary: boolean) => {
      if (isBinary) {
        console.log('收到二进制消息', message.toString().length, '字节')
      } else {
        const { header, payload } = JSON.parse(message.toString())
        // console.log('收到消息', header, payload, isBinary)
        this.emit(header.event, payload, isBinary)
        switch (header.event) {
          case 'task-started':
            this.sendingRunStart = false
            // https://decibri.com/docs/apis/node
            this.mic = new Decibri({ sampleRate: 16000, channels: 1 })
            this.mic.on('data', (chunk) => {
              this.send(chunk)
            })
            // this.mic.on('speech', () => console.log('😺Speech detected'))
            // this.mic.on('silence', () => console.log('😽Silence detected'))
            //console.log('收到task-started消息', payload)
            break
          case 'result-generated':
            // if (payload.output.sentence.sentence_end) {
            //   console.log('最终结果：', payload.output.sentence.text)
            // } else {
            //   console.log('流式识别：', payload.output.sentence.text)
            // }
            break
          case 'task-finished':
            this.mic?.stop()
            this.sendingFinishTask = false
            //console.log('收到task-finished消息', payload)
            break
          case 'error':
            console.log('收到error消息', payload)
            break
          default:
            console.log('收到其他消息', header.event)
            break
        }
      }
    })
  }
  // 是否已连接
  get isOpen() {
    return this.readyState === WebSocket.OPEN
  }
  // 开始监听
  start() {
    console.log('start', this.readyState)
    if (this.isOpen) {
      this.sendRunTask()
    } else {
      this.once('open', () => this.sendRunTask())
    }
  }
  // 停止监听
  stop() {
    this.sendFinishTask()
  }

  // 发送 run-task 指令
  private sendRunTask() {
    if (this.sendingRunStart) return
    this.taskId = randomBytes(16).toString('hex')
    const runTaskMessage = JSON.stringify({
      header: {
        action: 'run-task',
        task_id: this.taskId,
        streaming: 'duplex'
      },
      payload: {
        task_group: 'audio',
        task: 'asr',
        function: 'recognition',
        model: 'fun-asr-realtime',
        parameters: {
          sample_rate: 16000,
          format: 'wav'
        },
        input: {}
      }
    })
    this.send(runTaskMessage)
    this.sendingRunStart = true
    console.log('发送run-task指令', runTaskMessage)
  }

  // 发送 finish-task 指令
  sendFinishTask() {
    if (this.sendingFinishTask || !this.isOpen) {
      return
    }
    const finishTaskMessage = JSON.stringify({
      header: {
        action: 'finish-task',
        task_id: this.taskId,
        streaming: 'duplex'
      },
      payload: {
        input: {}
      }
    })
    this.send(finishTaskMessage)
    this.sendingFinishTask = true
    console.log('发送finish-task指令', finishTaskMessage)
  }
}
