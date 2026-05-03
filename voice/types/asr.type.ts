// ==================== 服务端事件 ====================

/** 识别结果中的字 */
export interface Word {
  begin_time: number
  end_time: number
  text: string
  punctuation: string
}

/** 识别结果句子 */
export interface Sentence {
  begin_time: number
  end_time: number | null
  text: string
  words: Word[]
  sentence_end: boolean
  heartbeat: boolean | null
}

/** result-generated 事件 */
export interface ResultGeneratedEvent {
  header: {
    task_id: string
    event: 'result-generated'
  }
  payload: {
    output: { sentence: Sentence }
    usage: { duration: number } | null
  }
}

/** task-started 事件 */
export interface TaskStartedEvent {
  header: { task_id: string; event: 'task-started' }
  payload: Record<string, never>
}

/** task-finished 事件 */
export interface TaskFinishedEvent {
  header: { task_id: string; event: 'task-finished' }
  payload: { output: Record<string, never> }
}

/** task-failed 事件 */
export interface TaskFailedEvent {
  header: {
    task_id: string
    event: 'task-failed'
    error_code: string
    error_message: string
  }
  payload: Record<string, never>
}

/** 服务端事件联合类型 */
export type ServerEvent =
  | TaskStartedEvent
  | ResultGeneratedEvent
  | TaskFinishedEvent
  | TaskFailedEvent

export type ServerEventMap = {
  'task-started': TaskStartedEvent
  'result-generated': ResultGeneratedEvent
  'task-finished': TaskFinishedEvent
  'task-failed': TaskFailedEvent
}

// ==================== WebSocket 配置 ====================

export interface ASRConfig {
  apiKey: string
  url?: string
  workspace?: string
}
