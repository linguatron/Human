/**
 * Narration aloud. Every text the app reads is recorded in advance (Yandex SpeechKit, built by
 * tools/voice.ts into public/voice/* and the manifest src/data/voice.json), so the app speaks with
 * one good voice and works offline. A text without a recording (edited after the last build) or a
 * recording that fails to play is read by the browser's own speech synthesis (Web Speech API), with
 * a Russian voice if the system has one. Off by default (the UI toggle persists it).
 */
import VOICE from '../data/voice.json';
import { voiceKey } from './voicekey';

interface VoiceManifest {
  /** SpeechKit voice of the recordings («irina:narrator»). */
  voice: string;
  format: string;
  /** voiceKey(text) → [file in public/voice/, seconds, build hash]. */
  items: Record<string, [string, number, string]>;
}

// (JSON arrays are typed as (string | number)[], not as the tuples the manifest holds)
const MANIFEST = VOICE as unknown as VoiceManifest;

/** 0.05 s of silence (8 kHz, 8-bit WAV): played inside the first user gesture so that later plays are allowed (iOS). */
function silence(): string {
  const n = 400;
  const b = new Uint8Array(44 + n).fill(128);
  const v = new DataView(b.buffer);
  const tag = (at: number, s: string) => { for (let i = 0; i < 4; i++) b[at + i] = s.charCodeAt(i); };
  tag(0, 'RIFF'); v.setUint32(4, 36 + n, true); tag(8, 'WAVE');
  tag(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, 8000, true); v.setUint32(28, 8000, true); v.setUint16(32, 1, true); v.setUint16(34, 8, true);
  tag(36, 'data'); v.setUint32(40, n, true);
  return URL.createObjectURL(new Blob([b], { type: 'audio/wav' }));
}

export class Narrator {
  /** Something can speak: recordings (an audio element) or the browser's speech synthesis. */
  readonly available: boolean;
  /** speechSynthesis exists in this browser. */
  private readonly synth: boolean;
  /** Recordings can be played (HTMLAudioElement exists and the manifest is not empty). */
  private readonly recorded: boolean;
  private audio: HTMLAudioElement | null = null;
  private voice: SpeechSynthesisVoice | null = null;
  private current: SpeechSynthesisUtterance | HTMLAudioElement | null = null;
  private gen = 0;

  constructor() {
    const ss = typeof window !== 'undefined' ? (window as Window & { speechSynthesis?: SpeechSynthesis }).speechSynthesis : undefined;
    this.synth = !!ss && typeof (globalThis as { SpeechSynthesisUtterance?: unknown }).SpeechSynthesisUtterance === 'function';
    this.recorded = typeof Audio === 'function' && Object.keys(MANIFEST.items).length > 0;
    this.available = this.synth || this.recorded;
    if (this.recorded) {
      const unlock = () => {
        window.removeEventListener('pointerdown', unlock, true);
        window.removeEventListener('keydown', unlock, true);
        const a = this.element();
        if (this.current === a) return;
        try {
          a.src = silence();
          a.play().catch(() => { /* not allowed after all: a recording that cannot start falls back to the system voice */ });
        } catch { /* no Blob URLs */ }
      };
      window.addEventListener('pointerdown', unlock, true);
      window.addEventListener('keydown', unlock, true);
    }
    if (!this.synth) return;
    this.pickVoice();
    // voices load asynchronously in Chrome
    try { ss!.addEventListener('voiceschanged', () => this.pickVoice()); } catch { /* old browsers */ }
  }

  /** A Russian voice speaks: the recordings, or a Russian system voice (otherwise the browser's default voice reads with lang ru-RU). */
  get hasRussianVoice(): boolean { return this.recorded || !!this.voice; }

  /** Speaking (or queued). */
  get speaking(): boolean { return this.current !== null; }

  /** The text has a recording (tests / automation). */
  hasRecording(text: string): boolean { return this.recorded && !!MANIFEST.items[voiceKey(text)]; }

  private pickVoice(): void {
    try {
      const voices = window.speechSynthesis.getVoices();
      const ru = voices.filter((v) => /^ru(-|_|$)/i.test(v.lang));
      this.voice = ru.find((v) => v.localService) ?? ru[0] ?? null;
    } catch { this.voice = null; }
  }

  private element(): HTMLAudioElement {
    if (!this.audio) {
      this.audio = new Audio();
      this.audio.preload = 'auto';
    }
    return this.audio;
  }

  /** Read `text`; `onEnd` runs once when it finishes or fails (not after cancel() / another speak()). */
  speak(text: string, onEnd?: () => void): void {
    this.cancel();
    if (!this.available || !text.trim()) { onEnd?.(); return; }
    const gen = ++this.gen;
    let done = false;
    const finish = () => {
      if (done || gen !== this.gen) return;
      done = true;
      this.current = null;
      onEnd?.();
    };
    const item = this.recorded ? MANIFEST.items[voiceKey(text)] : undefined;
    if (item) {
      const a = this.element();
      let fell = false;
      // the file is missing or cannot be decoded (or autoplay is blocked): the system voice reads it
      const fallback = () => {
        if (fell || done || gen !== this.gen) return;
        fell = true;
        a.onended = a.onerror = null;
        this.speakSynth(text, gen, finish);
      };
      a.onended = finish;
      a.onerror = fallback;
      a.src = `${import.meta.env.BASE_URL}voice/${item[0]}`;
      this.current = a;
      a.play().catch(fallback);
      return;
    }
    this.speakSynth(text, gen, finish);
  }

  private speakSynth(text: string, gen: number, finish: () => void): void {
    if (!this.synth) { finish(); return; }
    try {
      const u = new SpeechSynthesisUtterance(text);
      u.lang = this.voice?.lang ?? 'ru-RU';
      if (this.voice) u.voice = this.voice;
      u.rate = 1;
      u.onend = finish;
      u.onerror = finish;
      if (gen !== this.gen) return;
      this.current = u;
      window.speechSynthesis.speak(u);
    } catch {
      finish();
    }
  }

  cancel(): void {
    this.gen++;
    const had = this.current;
    this.current = null;
    if (this.audio) {
      this.audio.onended = this.audio.onerror = null;
      if (had === this.audio || !this.audio.paused) this.audio.pause();
    }
    if (!this.synth) return;
    try { if ((had && had !== this.audio) || window.speechSynthesis.speaking) window.speechSynthesis.cancel(); } catch { /* ignore */ }
  }
}
