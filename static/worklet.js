// Downsamples mic audio to 16 kHz mono Int16 and posts ~200 ms chunks to the main thread.
class PCMProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.pos = 0;
    this.out = [];
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    while (this.pos < ch.length - 1) {
      const i = Math.floor(this.pos), f = this.pos - i;
      this.out.push(ch[i] * (1 - f) + ch[i + 1] * f);
      this.pos += this.ratio;
    }
    this.pos = Math.max(0, this.pos - ch.length);
    if (this.out.length >= 3200) {
      const pcm = new Int16Array(this.out.length);
      for (let k = 0; k < this.out.length; k++) {
        const s = Math.max(-1, Math.min(1, this.out[k]));
        pcm[k] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      this.port.postMessage(pcm.buffer, [pcm.buffer]);
      this.out = [];
    }
    return true;
  }
}
registerProcessor("pcm-processor", PCMProcessor);
