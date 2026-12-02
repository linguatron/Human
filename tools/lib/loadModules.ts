/**
 * Resilient module loader for dev tools: imports each anatomy module file separately so a
 * module that is mid-edit (syntax/type error at import time) does not break tools for others.
 */
import { readdirSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { join, dirname } from 'node:path';
import type { AnatomyModule } from '../../src/anatomy/types';

const dir = join(dirname(fileURLToPath(import.meta.url)), '../../src/anatomy/modules');

export async function loadModules(only?: string[]): Promise<AnatomyModule[]> {
  const files = readdirSync(dir).filter((f) => f.endsWith('.ts') && f !== 'index.ts');
  const out: AnatomyModule[] = [];
  for (const f of files) {
    try {
      const m = await import(pathToFileURL(join(dir, f)).href);
      for (const v of Object.values(m)) {
        const am = v as AnatomyModule;
        if (am && typeof am === 'object' && typeof am.build === 'function' && typeof am.id === 'string') {
          if (!only || only.includes(am.id)) out.push(am);
        }
      }
    } catch (e) {
      console.warn(`warning: failed to import module file ${f}: ${(e as Error).message.split('\n')[0]}`);
    }
  }
  return out;
}
