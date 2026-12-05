/**
 * Key of a narration text in the recorded-voice manifest (src/data/voice.json, built by
 * tools/voice.ts): cyrb53 of the whitespace-normalised text, base 36. The same function runs in the
 * build tool and in the browser, so a text that changed simply has no recording and is read by the
 * browser's speech synthesis until the voice is rebuilt.
 */
export function voiceKey(text: string): string {
  const s = text.replace(/\s+/g, ' ').trim();
  let h1 = 0xdeadbeef;
  let h2 = 0x41c6ce57;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 2654435761);
    h2 = Math.imul(h2 ^ c, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return (4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(36).padStart(11, '0');
}
