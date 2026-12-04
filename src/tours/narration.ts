/**
 * «Озвучка» outside the guided tours: reads aloud the structure card when it is opened (I) and the
 * description of a teleport point on arrival, with the tours' Narrator (Web Speech API, a Russian
 * voice if the system has one, no external services). Off by default (AppState.narration, settings).
 * Reading stops when the user flies on (a movement key), teleports, closes the card or turns the
 * option off; during a guided tour the tour narrates its stops instead.
 */
import type { LabelDef, Poi } from '../anatomy/types';
import type { Narrator } from './narrator';

export interface NarrationHost {
  /** The option is on. */
  enabled(): boolean;
  /** A guided tour runs (it narrates its own stops). */
  touring(): boolean;
}

/** Text read for a structure card: name, description and facts. */
export function cardSpeech(label: LabelDef): string {
  const parts = [label.name.trim(), (label.desc ?? '').trim(), ...(label.facts ?? []).map((f) => f.trim())].filter(Boolean);
  return parts.map((p) => (/[.!?…]$/.test(p) ? p : `${p}.`)).join(' ');
}

/** Text read on arrival at a teleport point: its name and description. */
export function poiSpeech(poi: Pick<Poi, 'name' | 'desc'>): string {
  const parts = [poi.name.trim(), (poi.desc ?? '').trim()].filter(Boolean);
  return parts.map((p) => (/[.!?…]$/.test(p) ? p : `${p}.`)).join(' ');
}

export class Narration {
  /** What is being read ('card' / 'poi'), null when silent. */
  reading: 'card' | 'poi' | null = null;
  /** The text being read (tests / automation). */
  text = '';

  constructor(private readonly narrator: Narrator, private readonly host: NarrationHost) {}

  get available(): boolean { return this.narrator.available; }

  /** The card was opened on a structure (null: closed / nothing to read). */
  card(label: LabelDef | null): void {
    if (!label) { if (this.reading === 'card') this.stop(); return; }
    this.say('card', cardSpeech(label));
  }

  /** Arrived at a teleport point. */
  poi(poi: Pick<Poi, 'name' | 'desc'>): void {
    this.say('poi', poiSpeech(poi));
  }

  /** Silence (movement, a new teleport, the option turned off). */
  stop(): void {
    if (!this.reading) return;
    this.reading = null;
    this.text = '';
    // (a tour that started meanwhile speaks through the same narrator: leave it alone)
    if (!this.host.touring()) this.narrator.cancel();
  }

  private say(kind: 'card' | 'poi', text: string): void {
    if (!this.host.enabled() || this.host.touring() || !this.narrator.available || !text) return;
    this.reading = kind;
    this.text = text;
    this.narrator.speak(text, () => { if (this.text === text) { this.reading = null; this.text = ''; } });
  }
}
