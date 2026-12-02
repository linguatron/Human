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
