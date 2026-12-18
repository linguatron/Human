import { defineConfig } from 'vite';

export default defineConfig({
  server: { port: 5173, strictPort: false },
  worker: { format: 'es' },
  build: { target: 'es2022', sourcemap: true, chunkSizeWarningLimit: 2500 },
  // tests run in the scan space by default (tests/lib/scanSetup.ts; assets in public/skin/); HUMAN_SKIN=procedural: the procedural atlas
  test: {
    environment: 'node', include: ['tests/**/*.test.ts'],
    setupFiles: process.env.HUMAN_SKIN === 'procedural' ? [] : ['tests/lib/scanSetup.ts'],
  },
} as any);
