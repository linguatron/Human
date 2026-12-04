/**
 * Optional narration aloud with the browser's own speech synthesis (Web Speech API): a Russian
 * voice if the system has one, no external services. Off by default (the UI toggle persists it).
 */

export class Narrator {
  /** speechSynthesis exists in this browser. */
  readonly available: boolean;
  private voice: SpeechSynthesisVoice | null = null;
  private current: SpeechSynthesisUtterance | null = null;
  private gen = 0;

  constructor() {
    const ss = typeof window !== 'undefined' ? (window as Window & { speechSynthesis?: SpeechSynthesis }).speechSynthesis : undefined;
    this.available = !!ss && typeof (globalThis as { SpeechSynthesisUtterance?: unknown }).SpeechSynthesisUtterance === 'function';
    if (!this.available) return;
    this.pickVoice();
    // voices load asynchronously in Chrome
    try { ss!.addEventListener('voiceschanged', () => this.pickVoice()); } catch { /* old browsers */ }
  }

  /** A Russian voice was found (otherwise the browser's default voice reads with lang ru-RU). */
  get hasRussianVoice(): boolean { return !!this.voice; }

  /** Speaking (or queued). */
  get speaking(): boolean { return this.current !== null; }

  private pickVoice(): void {
    try {
      const voices = window.speechSynthesis.getVoices();
      const ru = voices.filter((v) => /^ru(-|_|$)/i.test(v.lang));
      this.voice = ru.find((v) => v.localService) ?? ru[0] ?? null;
    } catch { this.voice = null; }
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
    try {
      const u = new SpeechSynthesisUtterance(text);
      u.lang = this.voice?.lang ?? 'ru-RU';
      if (this.voice) u.voice = this.voice;
      u.rate = 1;
      u.onend = finish;
      u.onerror = finish;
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
    if (!this.available) return;
    try { if (had || window.speechSynthesis.speaking) window.speechSynthesis.cancel(); } catch { /* ignore */ }
  }
}
