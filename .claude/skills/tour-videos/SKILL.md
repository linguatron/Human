---
name: tour-videos
description: Сделать, поправить или переснять видео экскурсий на русском, английском или другом языке (YouTube, out/videos-<язык>, Яндекс Диск projects/Human/Video/vN) инструментами tools/video — видеоряд отдельно, плашки и озвучка отдельно. Use when asked to edit, record, re-record, translate or publish the tour videos («поправить текст в видео», «переозвучить фразу», «переснять видео», «ролики на другом языке»).
---

# Видео экскурсий

Полная инструкция: `tools/video/README.md`. Прочитайте её до начала работы: таблица в начале говорит, что запускать
для какой правки. Ниже — как выполнять шаги из Claude Code через встроенный браузер (`mcp__Claude_Browser__*`).

**Сначала определите, нужна ли съёмка.** Правка текста, плашки или фразы её не требует: достаточно `voice_vox.py` и
`compose.py`. Русские тексты и платная озвучка SpeechKit — только с согласия владельца.

1. **Серверы.**
   - Проверьте порт: `lsof -nP -iTCP:5810 -sTCP:LISTEN`. Если занят, посмотрите `curl -s http://127.0.0.1:5810/status`:
     идущую съёмку не останавливайте, возьмите `--port 5811` и этот же порт в сниппете и в `wait.py`.
   - Сервер съёмки: Bash с `run_in_background: true`, команда `python3 tools/video/plateserver.py`.
   - Dev-сервер: `preview_start` с `name: "dev"` из `.claude/launch.json`.
   - Озвучка VoxCPM2 в это время не должна работать: памяти на двоих не хватает.
2. **Вкладка.** Откройте **новую**: `preview_start` с `url: "http://localhost:5173/?devtool"`; остальные вкладки
   localhost:5173 закройте. Перезагрузка той же вкладки оставляет раздутый процесс.
3. **Запуск.** `javascript_tool` (`javascript_exec`, `tabId` новой вкладки) с текстом:
   ```js
   const t0 = performance.now();
   while (!(window.app && app.lod) && performance.now() - t0 < 30000) await new Promise((r) => setTimeout(r, 200));
   await new Promise((r) => setTimeout(r, 3000));
   (new Function(await (await fetch('http://127.0.0.1:5810/plate.js')).text()))();
   void __rec.run(['eye', ['breath', { stops: [7, 8] }]]);   // или 'all'
   await new Promise((r) => setTimeout(r, 8000));
   ({ status: __rec.status, error: __rec.error })
   ```
   `__rec.run` не ждите. Статус `<id>: warm-up` до двух минут — это нормально.
4. **Ожидание.** Bash с `run_in_background: true`: `python3 tools/video/wait.py <ids>`. Уведомление придёт само. При
   `STALLED` проверьте вкладку (`__rec.error`, `__rec.status`, `tabs_context`); снятые экскурсии (`done` в `/status`)
   сохраняются, остальные снимите в новой вкладке.
5. **Сборка и проверка.** `compose.py`, `package.ts`, `qc.py`, `review_prep.py` — как в README. Посмотрите сами листы
   `sheets/` и стыки `joins/`. Большую партию может проверить Workflow `.claude/workflows/tour-video-review.js`
   (`args.root` — абсолютный путь к репозиторию; для английских — ещё `work`, `new`, `groups`).
   Проблемы картинки, которых нет в опубликованной версии, — повод переснять остановку, а не публиковать.
6. **Публикация** — только с согласия владельца: YouTube (Studio во встроенном браузере: `studioserver.py` и
   `studio.js`, см. README) или Яндекс Диск (`publish.py`, только русские; спросите папку версии). Страницу Studio не
   покидайте, пока идёт загрузка.
7. **Уборка.** Остановите сервер съёмки (TaskStop своей задачи) и dev-сервер (`preview_stop`), закройте вкладку. Чужие
   процессы на этих портах не трогайте.

`out/` в git не входит, кроме текстов, субтитров и обложек. `out/videos-prev/` и `out/videos-hold/` без просьбы
владельца не удаляйте.
