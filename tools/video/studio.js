// Upload helper for the YouTube Studio page (the built-in browser has no file picker). Start studioserver.py, open
// https://studio.youtube.com/channel/<id>/videos/upload signed in to the channel and run this whole file in the page
// (paste its text: the site's Trusted Types do not let a page script evaluate a fetched string), then:
//   __yt.lang = 'en'; await __yt.fresh(); void __yt.inject('09_coronary_arteries');   // wait for «injected» in __yt.log
//   await __yt.meta(n); await __yt.playlist('Journey'); await __yt.subs(n); await __yt.vis(); await __yt.done();
// The names are the folders of out/youtube/<lang>/. Every step returns what the page shows afterwards: read it before
// the next one. A tool call lasts 45 s at most, so inject() runs in the background. Do not leave the page while an
// upload runs. The end screen and the card are set later on the edit page: endscreen(), card().
// Studio draws menus and lists only on a new frame, and a tab in the background gets none: when a step times out on
// something that should be there, take a screenshot (that draws a frame) and repeat the step.
(() => {
  const B = 'http://127.0.0.1:5830/';
  const S = (ms) => new Promise((r) => setTimeout(r, ms));
  const vis = (e) => e.getClientRects().length > 0;
  const W = async (f, n = 60) => { for (let i = 0; i < n; i++) { const v = f(); if (v) return v; await S(250); } throw new Error('timeout ' + f); };
  const D = () => document.querySelector('ytcp-uploads-dialog');
  const get = async (n) => { const r = await fetch(B + n); if (!r.ok) throw new Error(n + ' ' + r.status); return (await r.text()).replace(/\s+$/, ''); };
  const dialogs = () => [...document.querySelectorAll('tp-yt-paper-dialog, ytcp-dialog')].filter(vis);
  const button = (root, text) => [...(root?.querySelectorAll('ytcp-button, button') ?? [])].filter(vis).find((b) => b.innerText.trim() === text);
  const LANG = { ru: 'Русский', en: 'Английский' };
  const SERIES = { ru: 'Путешествие по телу человека', en: 'Journey Through the Human Body' }; // the playlists' titles
  const enter = (e) => e.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true, composed: true }));
  const put = (el, text) => {
    el.focus(); document.execCommand('selectAll', false); document.execCommand('insertText', false, text);
    el.dispatchEvent(new Event('input', { bubbles: true }));
  };
  const ed = () => document.querySelector('ytve-editor');
  const press = (e) => {
    const b = e.getBoundingClientRect(), o = { bubbles: true, composed: true, cancelable: true, clientX: b.x + b.width - 30, clientY: b.y + b.height / 2, button: 0 };
    for (const t of ['pointerdown', 'mousedown', 'pointerup', 'mouseup', 'click']) e.dispatchEvent(new (t.startsWith('p') ? PointerEvent : MouseEvent)(t, o));
  };
  const rows = () => [...(ed()?.querySelectorAll('ytve-endscreen-row #element') ?? [])];
  const pick = async (id) => { const c = await W(() => [...document.querySelectorAll('ytcp-entity-card')].filter(vis).find((e) => e.outerHTML.includes(`/${id}/`))); await S(700); c.click(); await S(2500); };
  const save = async () => {
    const b = document.querySelector('ytve-modal-host #save-button');
    if (b.getAttribute('aria-disabled') !== 'false') throw new Error('save disabled');
    b.click(); await W(() => !(ed() && vis(ed())), 40); await S(1500);
  };

  window.__yt = {
    lang: 'en', log: [], S, W,

    // the file goes through the origin's private file system: blobs of a tab are limited to about 2 GB in total
    async inject(n) {
      this.log.push('fetch ' + n);
      try {
        const h = await (await navigator.storage.getDirectory()).getFileHandle(n + '.mp4', { create: true });
        const r = await fetch(`${B}${n}/${n}.mp4`), size = +r.headers.get('content-length');
        if (!r.ok) throw new Error(r.status);
        await r.body.pipeTo(await h.createWritable());
        const g = await h.getFile();
        if (size && g.size !== size) throw new Error('size ' + g.size);
        const dt = new DataTransfer(); dt.items.add(new File([g], n + '.mp4', { type: 'video/mp4' }));
        const inp = D().querySelector('input[name=Filedata]');
        inp.files = dt.files; inp.dispatchEvent(new Event('change', { bubbles: true }));
        this.log.push(`injected ${n} ${g.size}`);
      } catch (e) { this.log.push(`ERROR ${n} ${e}`); }
    },
    async injected(n, s = 35) { for (let i = 0; i < s && !this.log.some((l) => /^(injected|ERROR)/.test(l) && l.includes(n)); i++) await S(1000); return this.log.slice(-2); },
    link() { return [...(D()?.querySelectorAll('a') ?? [])].map((a) => a.href).find((h) => /youtu\.be/.test(h)); },

    async meta(n) {
      const d = D(), title = await get(n + '/title.txt'), desc = await get(n + '/description.txt');
      await W(() => d.querySelector('#title-textarea #textbox'));
      put(d.querySelector('#title-textarea #textbox'), title); await S(500);
      put(d.querySelector('#description-textarea #textbox'), desc); await S(500);
      d.querySelector('tp-yt-paper-radio-button[name=VIDEO_MADE_FOR_KIDS_NOT_MFK]')?.click(); await S(400);
      if (!d.querySelector('input[aria-label="Теги"]')?.offsetParent) d.querySelector('#toggle-button')?.click();
      await S(1500);
      d.querySelector('tp-yt-paper-radio-button[name=VIDEO_HAS_ALTERED_CONTENT_NO]')?.click(); await S(400);
      const tags = (await get(n + '/tags.txt')).split(',').map((s) => s.trim()).filter(Boolean), inp = d.querySelector('input[aria-label="Теги"]');
      for (const t of tags) { inp.focus(); document.execCommand('insertText', false, t); enter(inp); await S(150); }
      const lang = d.querySelector('ytcp-form-language-input');
      (lang.querySelector('ytcp-dropdown-trigger, #dropdown-trigger, [role=button]') || lang).click(); await S(1200);
      // the list of languages takes a few seconds the first time; left open, it would cover the playlists
      (await W(() => [...document.querySelectorAll('tp-yt-paper-item, [role=option]')].filter(vis).find((e) => e.innerText.trim() === LANG[this.lang]))).click(); await S(800);
      const on = (name) => d.querySelector(`[name=${name}]`)?.hasAttribute('checked'), sd = d.querySelector('#description-textarea #textbox').innerText;
      return {
        link: this.link(), title: d.querySelector('#title-textarea #textbox').innerText === title, len: [sd.length, desc.length],
        next: sd.split('\n').find((l) => /Next tour|Следующая/.test(l)), notForKids: on('VIDEO_MADE_FOR_KIDS_NOT_MFK'), notAltered: on('VIDEO_HAS_ALTERED_CONTENT_NO'),
        chips: [d.querySelectorAll('ytcp-chip-bar ytcp-chip').length, tags.length], lang: lang.innerText.replace(/\s+/g, ' ').slice(0, 60),
        category: d.querySelector('#category')?.innerText?.replace(/\s+/g, ' ').slice(0, 40),
      };
    },

    // `name` = how the playlist's title begins; works in the upload dialog and on the edit page
    async playlist(name) {
      const pl = await W(() => (D() ?? document).querySelector('ytcp-video-metadata-playlists'));
      const ok = () => [...document.querySelectorAll('ytcp-playlist-dialog ytcp-button')].filter(vis).find((b) => /^(ОК|Готово)$/.test(b.innerText.trim()));
      if (D()) await W(() => this.link(), 160); // before the draft exists the list says «У вас нет плейлистов»
      for (let i = 0; i < 4; i++) {
        (pl.querySelector('ytcp-dropdown-trigger, [role=button]') || pl).click();
        const li = await W(() => [...document.querySelectorAll('ytcp-playlist-dialog ytcp-checkbox-group')].filter(vis).find((e) => e.innerText.trim().startsWith(name)), 16).catch(() => null);
        if (li) { await S(600); (li.querySelector('ytcp-checkbox-lit, #checkbox, [role=checkbox]') || li).click(); await S(800); }
        ok()?.click(); await S(1200);
        if (li) break;
      }
      return pl.innerText;
    },

    async subs(n) {
      const d = D(), name = `${n}.${this.lang}.srt`; d.querySelector('#step-badge-1')?.click(); await S(1500);
      const sec = [...d.querySelectorAll('*')].find((e) => e.children.length < 6 && /^Субтитры\n/.test(e.innerText || '') && e.querySelector('ytcp-button, button'));
      sec?.querySelector('ytcp-button, button')?.click(); await S(2000);
      [...document.querySelectorAll('ytcp-button, button, tp-yt-paper-item, [role=button], [role=menuitem]')].filter(vis)
        .find((e) => e.innerText.trim() === 'Загрузить файл' && e.closest('ytcp-dialog, tp-yt-paper-dialog, #dialog'))?.click(); await S(1500);
      const file = new File([await (await fetch(`${B}${n}/${name}`)).blob()], name, { type: 'application/x-subrip' });
      [...document.querySelectorAll('tp-yt-paper-radio-button')].filter(vis).find((e) => e.innerText.trim() === 'С временными кодами')?.click(); await S(400);
      const orig = HTMLInputElement.prototype.click; let injected = false;
      HTMLInputElement.prototype.click = function () {
        if (this.type !== 'file') return orig.call(this);
        const dt = new DataTransfer(); dt.items.add(file); this.files = dt.files; this.dispatchEvent(new Event('change', { bubbles: true })); injected = true;
      };
      try { button(dialogs().find((e) => e.innerText.startsWith('Выберите тип файла')), 'Продолжить')?.click(); await S(2500); } finally { HTMLInputElement.prototype.click = orig; }
      const e = dialogs().find((x) => x.innerText.includes('Изменение временных меток'));
      const head = e?.innerText?.match(/0:00:\d\d[\s\S]{0,80}/)?.[0];
      button(e, 'Готово')?.click(); await S(5000);
      return { injected, head, chip: d.querySelector('ytcp-video-metadata-captions-language-chip')?.innerText };
    },

    async vis() {
      const d = D(); d.querySelector('#step-badge-3')?.click(); await S(1500);
      const pub = d.querySelector('tp-yt-paper-radio-button[name=PUBLIC]'); pub?.click(); await S(800);
      return { public: pub?.hasAttribute('checked'), link: this.link(), footer: d.innerText.slice(-200) };
    },
    async done() { D().querySelector('#done-button')?.click(); await S(3500); return dialogs().map((e) => e.innerText.slice(0, 260)); },

    // a new upload dialog; the previous upload goes on behind it
    async fresh() {
      button(dialogs().find((e) => /Когда обработка видео завершится|После того как завершится обработка|опубликовано/.test(e.innerText)), 'Закрыть')?.click(); await S(1500);
      const c = [...document.querySelectorAll('ytcp-button')].filter(vis).find((b) => b.innerText.trim() === 'Создать');
      (c?.querySelector('button') ?? c)?.click();
      (await W(() => [...document.querySelectorAll('tp-yt-paper-item')].filter(vis).find((e) => /Добавить видео/.test(e.innerText)))).click();
      await W(() => D()?.querySelector('input[name=Filedata]')).catch(() => null); await S(800);
      return { text: D()?.innerText?.slice(0, 120), input: !!D()?.querySelector('input[name=Filedata]') };
    },
    async clean() { const dir = await navigator.storage.getDirectory(), out = []; for await (const [n] of dir.entries()) if (/^0\d_.*\.mp4$/.test(n)) { await dir.removeEntry(n); out.push(n); } return out; },

    // another video's edit page without a reload, so that this helper stays in the page
    async go(id) {
      const a = document.createElement('a'); a.href = `/video/${id}/edit`; document.body.appendChild(a); a.click(); a.remove();
      await W(() => document.querySelector('ytcp-video-metadata-editor')?.video?.videoId === id); await S(1500);
      return location.pathname;
    },
    // edit page (/video/<id>/edit). The template copies the layout, the playlist and the 12 s of the last saved video,
    // so the first video of a series is set by hand; `next` is the id of the next tour's video, `title` a part of its title
    async endscreen(next, title) {
      (await W(() => document.querySelector('#endscreen-editor-link'))).click();
      const tpl = () => ed() && [...ed().querySelectorAll('.title')].find((e) => e.textContent.trim() === 'Как в последнем видео');
      await W(tpl); await S(2000);
      const l = tpl(); (l.parentElement.querySelector('[role=button], button, svg, .template') || l.parentElement).dispatchEvent(new MouseEvent('click', { bubbles: true, composed: true }));
      await W(() => rows().length === 3); await S(1500);
      press(rows().find((e) => /^Видео/.test(e.textContent.trim())));
      const pen = await W(() => [...ed().querySelectorAll('.video-label yt-icon')].find(vis)); await S(500); pen.click(); await pick(next);
      const out = { rows: rows().map((e) => e.textContent.trim()), times: [...ed().querySelectorAll('input.ytve-formatted-input')].filter(vis).map((e) => e.value) };
      if (!out.rows.some((t) => t.startsWith('Видео') && t.includes(title))) throw new Error('wrong video ' + JSON.stringify(out));
      if (!out.rows.some((t) => t.startsWith('Плейлист') && t.includes(SERIES[this.lang]))) throw new Error('wrong playlist ' + JSON.stringify(out));
      await save(); return { ...out, saved: true };
    },
    // The card's time (m:ss:ff, the start of the closing line: events.json) needs real input, a scripted value saves as
    // 0:00:00. So: card(next), then with the mouse and the keyboard triple-click the time, type it, Return, click an
    // empty place, then cardSave(title, at). Set the viewport to 1500×950 first, or the save button is cut off.
    async card(next) {
      (await W(() => document.querySelector('#info-cards-editor-link'))).click();
      const add = () => ed() && [...ed().querySelectorAll('ytcp-icon-button')].find((e) => vis(e) && /ссылкой на ролик/.test(e.getAttribute('aria-label')));
      await W(add); await S(2500); add().click(); await pick(next);
      return ed().innerText.slice(0, 160);
    },
    async cardSave(title, at) {
      const card = ed().innerText.slice(0, 160);
      if (!card.includes(at) || !card.includes(title)) throw new Error('wrong card ' + card);
      await save(); return { card, saved: true };
    },
  };
  return 'studio ok';
})();
