---
name: tour-videos
description: Записать или переснять видео экскурсий (out/videos/*.mp4, Яндекс Диск projects/Human/Video/vN) инструментами tools/video — запись во встроенном браузере, проверка, публикация. Use when asked to record, re-record or fix the tour videos («переснять видео», «записать видео экскурсии», «обновить видео»).
---

# Видео экскурсий

Полная инструкция: `tools/video/README.md`. Прочитайте её до начала работы. Ниже описано, как выполнять её шаги
из Claude Code через встроенный браузер (`mcp__Claude_Browser__*`).

1. **Подготовка.**
   - Выполните `npx tsx tools/video/expected.ts out/video-work/expected.json`. Если у текста нужной экскурсии нет
     записи («without a recording»), остановитесь и скажите владельцу: нужна озвучка (`tools/voice.ts build`), а это
     платный вызов API с ключом, который владелец даёт отдельно.
   - Выполните `ls out/videos-new`. Если там есть файлы, покажите их владельцу и с его согласия переложите в
     `out/videos-hold/`, ничего не удаляя.
2. **Серверы.**
   - Проверьте порт: `lsof -nP -iTCP:5810 -sTCP:LISTEN`. Если порт занят, прочитайте
     `curl -s http://127.0.0.1:5810/status`. Если там идёт запись или сборка, не останавливайте её: возьмите
     `--port 5811` и этот же порт в сниппете и в `wait.py`.
   - Сервер записи: Bash с `run_in_background: true`, команда `python3 tools/video/recserver.py`.
   - Dev-сервер: `preview_start` с `name: "dev"` из `.claude/launch.json`.
3. **Вкладка.**
   - Откройте **новую** вкладку: `preview_start` с `url: "http://localhost:5173/"`, это новый процесс рендерера.
   - Вызовите `tabs_context` и запомните `tabId` новой вкладки; передавайте его в каждый `javascript_tool`.
   - Закройте `tabs_close` все остальные вкладки localhost:5173, в том числе открытую dev-сервером и прежнюю
     вкладку записи. Перезагрузка той же вкладки через `navigate` оставляет раздутый процесс.
4. **Запуск.** `javascript_tool` (`action: "javascript_exec"`, ваш `tabId`) с текстом:
   ```js
   const t0 = performance.now();
   while (!(window.app && app.lod) && performance.now() - t0 < 30000) await new Promise((r) => setTimeout(r, 200));
   await new Promise((r) => setTimeout(r, 3000));
   (new Function(await (await fetch('http://127.0.0.1:5810/rec.js')).text()))();
   void __rec.run(['hearing', 'systemic']);   // или 'all'
   await new Promise((r) => setTimeout(r, 15000));
   ({ status: __rec.status, error: __rec.error })
   ```
   - `__rec.run` не ждите: запись длится десятки минут.
   - Статус `starting` или `<id>: warm-up` с `error: null` до минуты — это нормально.
   - Запись идёт, когда статус показывает `<id>: intro N` или `<id>: frame N`.
5. **Ожидание.** Bash с `run_in_background: true`: `python3 tools/video/wait.py <ids|all>`. Уведомление придёт само,
   опрашивать не нужно.
   - При `STALLED` проверьте вкладку по её `tabId` (`__rec.error`, `__rec.status`) и `tabs_context`.
   - Если вкладка упала или перезагрузилась, посмотрите, какие экскурсии уже в состоянии `done` (`/status`).
     Начните с шага 3 и запишите только оставшиеся. `wait.py` перезапустите с ними же.
6. **Проверка.**
   - Запустите `python3 tools/video/qc.py <ids|all>` и `python3 tools/video/review_prep.py <ids|all>`.
   - Затем запустите Workflow с `scriptPath: ".claude/workflows/tour-video-review.js"` и
     `args: { root: "<абсолютный путь к репозиторию>", groups: [...] }`. `groups` нужен, только если записаны не все видео.
   - Владельцу сообщите вердикты, подтверждённые проблемы с секундами и то, есть ли они в опубликованных видео.
   - Если проверка нашла проблему, видео не публикуйте и спросите владельца, что делать. Проблема может быть
     в маршруте (`src/data/tours.ts`) или в анатомии, а не в записи: такие места перечислены в README, «Неполадки».
7. **Публикация** — только после явного согласия владельца, потому что меняет видео на Яндекс Диске.
   - На Яндекс Диске у каждой версии своя папка: `Video/v1`, `Video/v2`, … Спросите владельца, в какую папку
     публиковать: в новую, следующую по номеру, или заменить видео в существующей.
   - `python3 tools/video/publish.py publish <ids|all> --to vN` — передайте ровно те экскурсии, что прошли
     проверку. Флаг `--replace` добавляйте, только если владелец попросил заменить видео в существующей папке.
   - Через минуту-две выполните `python3 tools/video/publish.py check <ids|all>`. Повторяйте, пока все не станут
     `uploaded`.
8. **Уборка.**
   - Остановите сервер записи через TaskStop своей фоновой задачи, а dev-сервер — через `preview_stop`.
   - Закройте вкладку записи.
   - Чужие процессы на этих портах не трогайте.

Видео в git не входят: `out/` в `.gitignore`. `out/videos-prev/` хранит все прежние версии; не удаляйте её и
`out/videos-hold/` без просьбы владельца.
