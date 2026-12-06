import './ui/styles.css';
import { App } from './app/App';

const root = document.getElementById('app')!;
const app = new App(root);
app.start().catch((e) => {
  console.error(e);
  const d = document.createElement('div');
  d.className = 'fatal';
  d.textContent = 'Не удалось запустить: ' + String(e?.message ?? e);
  root.replaceChildren(d);
});
(window as unknown as { app: App }).app = app;

// dev tooling (tools/video, tools/views): ?devtool=http://127.0.0.1:<port>/<script> runs a script of a local
// tool server after every load (also after Vite's full reloads), never in a build
if (import.meta.env.DEV) {
  const tool = new URLSearchParams(location.search).get('devtool');
  if (tool && /^http:\/\/127\.0\.0\.1:\d+\/[\w./-]+$/.test(tool)) {
    fetch(tool).then((r) => r.text()).then((code) => new Function(code)()).catch((e) => console.error('devtool', e));
  }
}
