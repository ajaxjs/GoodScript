import { spawn, ChildProcess } from 'child_process'
import path from 'path'
import { fileURLToPath } from 'url'
import mitt from 'mitt'

// ====================== 配置 ======================
const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)
const PYTHON_SCRIPT = path.join(__dirname, 'detector.py') // 请确保路径正确

// 可选：如果你的 Python 不是系统默认的 python/python3，可以指定完整路径
// const PYTHON_CMD = 'python3';   // Windows 可能用 'python'
const PYTHON_CMD = 'python'

class OpenWake {
  private emitter = mitt()
  private pythonProcess: ChildProcess | null = null
  // constructor() {}
  on(event: string, callback: (data: unknown) => void): void {
    this.emitter.on(event, callback)
  }
  off(event: string, callback: (data: unknown) => void): void {
    this.emitter.off(event, callback)
  }
  /**
   * 启动唤醒服务
   */
  start(): void {
    // 后续有必要，可以做成配置动态传参
    const pythonProcess = spawn(PYTHON_CMD, [PYTHON_SCRIPT, '--wakewords', 'hey_jarvis,alexa'], {
      stdio: ['ignore', 'pipe', 'pipe'], // stdin 忽略，stdout 和 stderr 管道
      env: {
        ...process.env,
        PYTHONUNBUFFERED: '1' // 关键：禁用 Python 输出缓冲，实时输出
      }
    })

    // ====================== 处理 stdout（JSON 事件） ======================
    pythonProcess.stdout.on('data', (data) => {
      const lines = data.toString().trim().split('\n')
      for (const line of lines) {
        if (!line.trim()) continue
        try {
          const event = JSON.parse(line)
          this.emitter.emit(event.type, event)
          if (event.type === 'status') {
            this.emitter.emit(event.status, event)
          }
        } catch (error) {
          this.emitter.emit('error', {
            type: 'error',
            message: `${(error as Error).message}(${line})`
          })
        }
      }
    })
    // ====================== 处理 stderr（Python 的错误日志） ======================
    pythonProcess.stderr.on('data', (data) => {
      this.emitter.emit('error', { type: 'error', message: data.toString().trim() })
    })

    pythonProcess.on('error', (err) => {
      this.emitter.emit('error', { type: 'error', message: err.message })
    })

    // ====================== 进程退出处理 ======================
    pythonProcess.on('close', (code) => {
      this.emitter.emit('error', { type: 'error', message: `Python 唤醒进程退出，退出码: ${code}` })
      // 可选择自动重启
      // setTimeout(() => startWakeWordService(), 2000);
    })
    this.pythonProcess = pythonProcess
  }
  /**
   * 停止唤醒服务
   */
  stop(): void {
    this.emitter.emit('error', { type: 'error', message: '正在停止唤醒服务...' })
    this.pythonProcess?.kill('SIGINT')
  }
}

export default OpenWake
