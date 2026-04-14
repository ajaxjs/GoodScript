import * as ort from 'onnxruntime-web';
import mitt from 'mitt';

/**
 *  唤醒词识别 - 有空做成独立的模块
    const wake = new OpenWake();
    await wake.init();

    wake.on('status', s => console.log('状态:', s));
    wake.on('vad', v => console.log('VAD:', v));
    wake.on('speech', () => console.log('说话中'));
    wake.on('speechEnd', () => console.log('说话结束'));

    wake.on('score', ({ name, score }) => {
        // 图表
    });

    wake.on('detect', ({ name, score }) => {
        console.log('唤醒:', name, score);
    });

    // 开始监听
    await wake.start();

    // 停止
    // wake.stop();
 */

// OpenWake.js
export default class OpenWake {
    constructor(options = {}) {
        this.sampleRate = options.sampleRate || 16000;
        this.frameSize = options.frameSize || 1280;
        this.executionProvider = options.executionProvider || 'wasm';

        this.modelsConfig = options.models || {
            alexa: 'models/alexa_v0.1.onnx',
            hey_mycroft: 'models/hey_mycroft_v0.1.onnx',
            hey_jarvis: 'models/hey_jarvis_v0.1.onnx',
            hey_rhasspy: 'models/hey_rhasspy_v0.1.onnx'
        };

        // 👉 mitt 事件系统
        this.emitter = mitt();

        // audio
        this.audioContext = null;
        this.workletNode = null;
        this.mediaStream = null;
        this.gainNode = null;

        // 状态
        this.isListening = false;
        this.isCoolingDown = false;

        // VAD
        this.vadState = { h: null, c: null };
        this.isSpeechActive = false;
        this.vadHangoverCounter = 0;
        this.VAD_HANGOVER_FRAMES = 12;

        // buffer
        this.mel_buffer = [];
        this.embedding_buffer = [];

        this.models = {};
    }

    // =========================
    // 事件 API（对外）
    // =========================
    on(type, handler) {
        this.emitter.on(type, handler);
    }

    off(type, handler) {
        this.emitter.off(type, handler);
    }

    emit(type, payload) {
        this.emitter.emit(type, payload);
    }

    // =========================
    // 初始化模型
    // =========================
    async init() {
        const opt = { executionProviders: [this.executionProvider] };

        this.melspecModel = await ort.InferenceSession.create('models/melspectrogram.onnx', opt);
        this.embeddingModel = await ort.InferenceSession.create('models/embedding_model.onnx', opt);
        this.vadModel = await ort.InferenceSession.create('models/silero_vad.onnx', opt);

        for (const name in this.modelsConfig) {
            this.models[name] = {
                session: await ort.InferenceSession.create(this.modelsConfig[name], opt),
                scores: new Array(50).fill(0)
            };
        }

        this.resetState();
    }

    resetState() {
        this.mel_buffer = [];

        this.embedding_buffer = Array.from({ length: 16 }, () =>
            new Float32Array(96).fill(0)
        );

        const shape = [2, 1, 64];
        this.vadState.h = new ort.Tensor('float32', new Float32Array(128), shape);
        this.vadState.c = new ort.Tensor('float32', new Float32Array(128), shape);

        this.isSpeechActive = false;
        this.vadHangoverCounter = 0;
        this.isCoolingDown = false;

        for (const k in this.models) {
            this.models[k].scores.fill(0);
        }
    }

    // =========================
    // 🎯 start（核心新增）
    // =========================
    async start(deviceId) {
        if (this.isListening) return;

        this.resetState();
        this.emit('status', 'starting');

        try {
            this.mediaStream = await navigator.mediaDevices.getUserMedia({
                audio: deviceId ? { deviceId: { exact: deviceId } } : true
            });

            this.audioContext = new AudioContext({
                sampleRate: this.sampleRate
            });

            const source = this.audioContext.createMediaStreamSource(this.mediaStream);

            // 音量控制
            this.gainNode = this.audioContext.createGain();
            this.gainNode.gain.value = 1;

            // worklet
            const code = `
                class AudioProcessor extends AudioWorkletProcessor {
                    bufferSize = ${this.frameSize};
                    _buffer = new Float32Array(this.bufferSize);
                    _pos = 0;
                    process(inputs) {
                        const input = inputs[0][0];
                        if (input) {
                            for (let i = 0; i < input.length; i++) {
                                this._buffer[this._pos++] = input[i];
                                if (this._pos === this.bufferSize) {
                                    this.port.postMessage(this._buffer);
                                    this._pos = 0;
                                }
                            }
                        }
                        return true;
                    }
                }
                registerProcessor('audio-processor', AudioProcessor);
            `;

            const blob = new Blob([code], { type: 'application/javascript' });
            const url = URL.createObjectURL(blob);

            await this.audioContext.audioWorklet.addModule(url);

            this.workletNode = new AudioWorkletNode(this.audioContext, 'audio-processor');

            this.workletNode.port.onmessage = async (e) => {
                const chunk = e.data;
                if (!chunk) return;

                await this.process(chunk);
            };

            source.connect(this.gainNode);
            this.gainNode.connect(this.workletNode);
            this.workletNode.connect(this.audioContext.destination);

            this.isListening = true;
            this.emit('status', 'listening');

        } catch (err) {
            this.emit('error', err);
            this.stop();
        }
    }

    stop() {
        if (!this.isListening) return;

        this.mediaStream?.getTracks().forEach(t => t.stop());
        this.workletNode?.disconnect();
        this.gainNode?.disconnect();
        this.audioContext?.close();

        this.isListening = false;
        this.emit('status', 'stopped');
    }

    // =========================
    // VAD
    // =========================
    async runVad(chunk) {
        const tensor = new ort.Tensor('float32', chunk, [1, chunk.length]);
        const sr = new ort.Tensor('int64', [BigInt(this.sampleRate)], []);

        const res = await this.vadModel.run({
            input: tensor,
            sr,
            h: this.vadState.h,
            c: this.vadState.c
        });

        this.vadState.h = res.hn;
        this.vadState.c = res.cn;

        return res.output.data[0] > 0.5;
    }

    async process(chunk) {
        const vad = await this.runVad(chunk);

        this.emit('vad', vad);

        if (vad) {
            this.isSpeechActive = true;
            this.vadHangoverCounter = this.VAD_HANGOVER_FRAMES;
        } else if (this.isSpeechActive) {
            this.vadHangoverCounter--;
            if (this.vadHangoverCounter <= 0) {
                this.isSpeechActive = false;
                this.emit('speechEnd');
            }
        }

        if (this.isSpeechActive) {
            this.emit('speech');
        }

        await this.runInference(chunk);
    }

    async runInference(chunk) {
        const melTensor = new ort.Tensor('float32', chunk, [1, this.frameSize]);
        const melOut = await this.melspecModel.run({
            [this.melspecModel.inputNames[0]]: melTensor
        });

        let mel = melOut[this.melspecModel.outputNames[0]].data;

        for (let i = 0; i < mel.length; i++) {
            mel[i] = mel[i] / 10 + 2;
        }

        for (let i = 0; i < 5; i++) {
            this.mel_buffer.push(
                new Float32Array(mel.subarray(i * 32, (i + 1) * 32))
            );
        }

        while (this.mel_buffer.length >= 76) {
            const flat = new Float32Array(76 * 32);
            const win = this.mel_buffer.slice(0, 76);

            win.forEach((f, i) => flat.set(f, i * 32));

            const embOut = await this.embeddingModel.run({
                [this.embeddingModel.inputNames[0]]:
                    new ort.Tensor('float32', flat, [1, 76, 32, 1])
            });

            const emb = embOut[this.embeddingModel.outputNames[0]].data;

            this.embedding_buffer.shift();
            this.embedding_buffer.push(new Float32Array(emb));

            const finalInput = new Float32Array(16 * 96);
            this.embedding_buffer.forEach((e, i) =>
                finalInput.set(e, i * 96)
            );

            await this.runClassifier(finalInput);

            this.mel_buffer.splice(0, 8);
        }
    }

    async runClassifier(input) {
        const tensor = new ort.Tensor('float32', input, [1, 16, 96]);

        for (const name in this.models) {
            const m = this.models[name];

            const res = await m.session.run({
                [m.session.inputNames[0]]: tensor
            });

            const score = res[m.session.outputNames[0]].data[0];

            m.scores.shift();
            m.scores.push(score);

            this.emit('score', { name, score });

            if (
                score > 0.5 &&
                this.isSpeechActive &&
                !this.isCoolingDown
            ) {
                this.isCoolingDown = true;

                this.emit('detect', { name, score });

                setTimeout(() => {
                    this.isCoolingDown = false;
                }, 2000);
            }
        }
    }
}