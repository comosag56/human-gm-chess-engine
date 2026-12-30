// Synthesized tactile chess sound effects using Web Audio API (zero external files).
const ChessAudio = (() => {
  let ctx = null;
  let muted = false;

  function ensureCtx() {
    if (muted) return null;
    if (!ctx && (window.AudioContext || window.webkitAudioContext)) {
      ctx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (ctx && ctx.state === "suspended") {
      ctx.resume().catch(() => {});
    }
    return ctx;
  }

  function tone({ freq = 220, endFreq = 90, duration = 0.08, type = "triangle", gain = 0.14, delay = 0 }) {
    const c = ensureCtx();
    if (!c) return;
    const t = c.currentTime + delay;
    const osc = c.createOscillator();
    const g = c.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, t);
    if (endFreq !== freq) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(endFreq, 20), t + duration);
    }
    g.gain.setValueAtTime(0.0001, t);
    g.gain.linearRampToValueAtTime(gain, t + 0.006);
    g.gain.exponentialRampToValueAtTime(0.0001, t + duration);
    osc.connect(g);
    g.connect(c.destination);
    osc.start(t);
    osc.stop(t + duration + 0.01);
  }

  function noiseBurst(duration = 0.045, gain = 0.09, cutoff = 1100, delay = 0) {
    const c = ensureCtx();
    if (!c) return;
    const t = c.currentTime + delay;
    const length = Math.floor(c.sampleRate * duration);
    const buffer = c.createBuffer(1, length, c.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < length; i++) {
      data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (length * 0.25));
    }
    const src = c.createBufferSource();
    src.buffer = buffer;
    const filter = c.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(cutoff, t);
    const g = c.createGain();
    g.gain.setValueAtTime(gain, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + duration);
    src.connect(filter);
    filter.connect(g);
    g.connect(c.destination);
    src.start(t);
  }

  return {
    setMuted(v) {
      muted = Boolean(v);
    },
    isMuted() {
      return muted;
    },
    playMove() {
      tone({ freq: 240, endFreq: 95, duration: 0.075, type: "triangle", gain: 0.16 });
      noiseBurst(0.032, 0.06, 900);
    },
    playCapture() {
      tone({ freq: 185, endFreq: 60, duration: 0.11, type: "triangle", gain: 0.2 });
      noiseBurst(0.055, 0.14, 1650);
    },
    playCastle() {
      tone({ freq: 210, endFreq: 90, duration: 0.07, type: "triangle", gain: 0.13, delay: 0 });
      tone({ freq: 260, endFreq: 110, duration: 0.07, type: "triangle", gain: 0.13, delay: 0.085 });
    },
    playCheck() {
      tone({ freq: 520, endFreq: 480, duration: 0.16, type: "sine", gain: 0.11 });
      tone({ freq: 780, endFreq: 740, duration: 0.14, type: "sine", gain: 0.05, delay: 0.02 });
    },
    playGameOver() {
      tone({ freq: 392, endFreq: 392, duration: 0.28, type: "sine", gain: 0.1, delay: 0 });
      tone({ freq: 493.88, endFreq: 493.88, duration: 0.3, type: "sine", gain: 0.1, delay: 0.09 });
      tone({ freq: 587.33, endFreq: 587.33, duration: 0.42, type: "sine", gain: 0.1, delay: 0.18 });
    },
  };
})();
