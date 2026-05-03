// import 'dotenv/config'
// import mitt from 'mitt'
import Decibri from 'decibri'
import WebSocket from 'ws'
import { randomBytes } from 'crypto'

export default class TtsTask extends WebSocket {
  taskId: string | null = null
  taskStarted: boolean = false
  sendingRunTask: boolean = false
  sendingFinishTask: boolean = false
  private msgQueue: string[] = []
  private speaker: Decibri.DecibriOutput | null = null
  constructor() {
    super('wss://dashscope.aliyuncs.com/api-ws/v1/inference/', {
      headers: {
        Authorization: `bearer ${process.env.DASHSCOPE_API_KEY}`
      }
    })
    this.on('message', (data: WebSocket.Data, isBinary: boolean) => {
      if (isBinary) {
        this.speaker?.write(data)
      } else {
        const { header, payload } = JSON.parse(data.toString())
        // 触发子事件
        this.emit(header.event, payload)
        switch (header.event) {
          case 'task-started':
            this.taskStarted = true
            this.sendingRunTask = false
            this.flushMsgQueue()
            break
          case 'task-finished':
            this.taskStarted = false
            this.sendingFinishTask = false
            console.log('-----结束任务-----', this.taskId)
            break
          case 'result-generated':
            if (payload.output.type === 'sentence-end') {
              this.emit('sentence-end', payload)
              console.log('合成完成：', payload.output.original_text)
            } else {
              // console.log('流式返回：', payload.output)
            }
            break
          default:
            break
        }
      }
    })
  }
  // 是否已连接
  get isOpen() {
    return this.readyState === WebSocket.OPEN
  }
  // 开始任务
  start() {
    // 防止重复发送
    if (this.sendingRunTask) {
      console.log('run-task 指令已发送，等待响应（防止重复发送）')
      return
    }
    if (this.isOpen) {
      this.sendRunTask()
    } else {
      this.on('open', () => this.sendRunTask())
    }
  }
  // 停止任务
  stop() {
    this.sendFinishTask()
    this.speaker?.end()
    this.speaker = null
    console.log('-----停止任务-----')
  }
  // 语音合成并播放
  say(text: string) {
    const msg = JSON.stringify(this.packMsg(text))
    if (this.isOpen && this.taskStarted) {
      this.send(msg)
      console.log('发送消息', text)
    } else {
      this.start()
      this.msgQueue.push(text)
      console.log('加入队列', text)
    }
  }
  // 合并发送队列中的消息
  flushMsgQueue() {
    if (this.msgQueue.length === 0) return
    console.log('合并队列并发送', this.msgQueue.join(''))
    const msg = JSON.stringify(this.packMsg(this.msgQueue.join('')))
    this.send(msg)
    this.msgQueue = []
  }
  // 打包消息
  private packMsg(text: string) {
    return {
      header: {
        action: 'continue-task',
        task_id: this.taskId,
        streaming: 'duplex'
      },
      payload: {
        input: {
          text
        }
      }
    }
  }
  // 发送 run-task 指令
  private sendRunTask() {
    // 防止重复发送
    if (this.sendingRunTask) {
      return
    }
    if (!this.speaker) {
      this.speaker = new Decibri.DecibriOutput({ sampleRate: 16000, channels: 1 })
      this.speaker.on('error', (err) => {
        console.error('DecibriOutput 错误:', err)
      })
    }
    this.taskId = randomBytes(16).toString('hex')
    const runTaskMessage = JSON.stringify({
      header: {
        action: 'run-task',
        task_id: this.taskId,
        streaming: 'duplex'
      },
      payload: {
        task_group: 'audio',
        task: 'tts',
        function: 'SpeechSynthesizer',
        model: 'cosyvoice-v3-flash',
        parameters: {
          text_type: 'PlainText',
          voice: 'longanyang', // 音色
          format: 'pcm', // 音频格式
          sample_rate: 16000, // 采样率
          volume: 50, // 音量
          rate: 1, // 语速
          pitch: 1, // 音调
          enable_ssml: false // 是否开启SSML功能。如果enable_ssml设为true，只允许发送一次continue-task指令，否则会报错“Text request limit violated, expected 1.”
        },
        input: {}
      }
    })
    console.log('发送run-task指令', runTaskMessage)
    this.send(runTaskMessage)
    this.sendingRunTask = true
  }
  // 发送 finish-task 指令
  sendFinishTask() {
    if (this.sendingFinishTask) {
      return
    }
    const finishTaskMessage = {
      header: {
        action: 'finish-task',
        task_id: this.taskId,
        streaming: 'duplex'
      },
      payload: {
        input: {}
      }
    }
    this.send(JSON.stringify(finishTaskMessage))
    console.log('发送finish-task指令', finishTaskMessage)
    this.sendingFinishTask = true
  }
}
