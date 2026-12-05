/**
 * Recorded narration (tools/voice.ts): the text key shared by the build tool and the browser,
 * the speech-text transform (readings + stress lexicon), request splitting and the manifest.
 */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { voiceKey } from '../src/tours/voicekey';
import { applyStress, loadReadings, loadStress, splitSpeech, toSpeech } from '../tools/lib/speech';

const ROOT = join(import.meta.dirname, '..');

describe('voiceKey', () => {
  it('is stable and ignores whitespace differences', () => {
    expect(voiceKey('Трахея. Хрящевая трубка.')).toBe(voiceKey('  Трахея.\n Хрящевая   трубка. '));
    expect(voiceKey('Трахея.')).not.toBe(voiceKey('Трахеи.'));
    expect(voiceKey('a')).toMatch(/^[0-9a-z]{11}$/);
  });
});

describe('speech text', () => {
  const stress = { 'пищевод': 'пищев+од', 'органы': '+органы', 'двенадцатиперстная': 'двенадцатип+ерстная', 'ушко': '+ушко' };

  it('applies the stress lexicon keeping the letter case', () => {
    expect(toSpeech('Пищевод и органы.', [], stress).speech).toBe('Пищев+од и +органы.');
    expect(toSpeech('ОРГАНЫ', [], stress).speech).toBe('+ОРГАНЫ');
  });

  it('marks the parts of a hyphenated word and leaves marked words alone', () => {
    expect(toSpeech('ушко-пищевод', [], stress).speech).toBe('+ушко-пищев+од');
    expect(toSpeech('пищ+евод', [], stress).speech).toBe('пищ+евод');
  });

  it('turns combining acute accents into stress marks', () => {
    expect(toSpeech('у́же и бо́льшим', [], stress).speech).toBe('+уже и б+ольшим');
  });

  it('applies readings in one pass, longest first, and reports the missing ones', () => {
    const r = toSpeech('около 12 мм, а не 2 мм', [
      { from: '12 мм', to: 'двен+адцати миллим+етров' },
      { from: '2 мм', to: 'два миллим+етра' },
      { from: '7 см', to: 'семь сантим+етров' },
    ], stress);
    expect(r.speech).toBe('около двен+адцати миллим+етров, а не два миллим+етра');
    expect(r.missing).toEqual(['7 см']);
  });

  it('rejects a lexicon entry that does not spell the word', () => {
    expect(applyStress('Пищевод', 'пищев+од')).toBe('Пищев+од');
    expect(applyStress('пищевод', 'пищев+ад')).toBeNull();
  });

  it('splits long texts at sentence boundaries within the limit', () => {
    const s = 'Первое предложение довольно длинное. Второе тоже не короткое! Третье: а вот здесь, внутри, есть запятые, точки с запятой; и тире — много всего.';
    const parts = splitSpeech(s, 60);
    expect(parts.join(' ')).toBe(s);
    for (const p of parts) expect(p.length).toBeLessThanOrEqual(60);
    expect(splitSpeech('Коротко. Ещё.', 60)).toEqual(['Коротко. Ещё.']);
  });
});

describe('voice data', () => {
  it('the stress lexicon spells its words and marks each one', () => {
    for (const [w, s] of Object.entries(loadStress())) {
      expect(s.replace(/\+/g, ''), w).toBe(w);
      expect(s, w).toMatch(/\+[аеёиоуыэюя]/);
      expect(s, w).not.toMatch(/\+(?![аеёиоуыэюя])/);
    }
  });

  it('readings are non-empty replacements', () => {
    for (const [id, rs] of Object.entries(loadReadings())) {
      for (const r of rs) {
        expect(r.from.length, id).toBeGreaterThan(0);
        expect(r.to.length, id).toBeGreaterThan(0);
      }
    }
  });

  it('every recording of the manifest exists', () => {
    const m = JSON.parse(readFileSync(join(ROOT, 'src/data/voice.json'), 'utf8')) as { items: Record<string, [string, number, string]> };
    for (const [key, [file, sec]] of Object.entries(m.items)) {
      expect(file, key).toMatch(/^[0-9a-z]{11}\.(ogg|mp3|m4a|webm)$/);
      expect(sec, key).toBeGreaterThan(0.3);
      expect(existsSync(join(ROOT, 'public/voice', file)), file).toBe(true);
    }
  });
});
