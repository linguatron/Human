/**
 * Quizzes: name logic (what may be offered together), the hand-written facts, the question bank built
 * from the real atlas (every «Найди» target is named by the HUD at its view, with that view's layers;
 * «Что это?» options are distinct, of the same system, never confusable), rounds and scoring, the
 * best-results storage (malformed data), the session flow and the narration of cards / teleports.
 */
import { describe, it, expect, beforeAll } from 'vitest';
import { MODULES } from '../src/anatomy/modules';
import { buildAnatomy, type Anatomy } from '../src/anatomy/registry';
import { AnatomyRuntime } from '../src/anatomy/runtime';
import { LAYERS, type LabelDef, type LayerId, type Poi } from '../src/anatomy/types';
import { AppState } from '../src/app/state';
import { probeNow } from '../src/app/probe';
import { assignHotkeys, BUILTIN_POIS } from '../src/data/pois';
import { QUIZ_EXCLUDE, QUIZ_FACTS, QUIZ_GROUPS, QUIZ_PLACES, QUIZ_TOPICS, TF_OPTIONS } from '../src/data/quiz';
import { QuizBank, ROUND_SIZE, rng, type Concept, type WhatQuestion } from '../src/quiz/bank';
import { baseName, confusable, matchKeys, stems } from '../src/quiz/names';
import { POINTS, QuizRound } from '../src/quiz/round';
import { BestStore, QUIZ_STORE_KEY, better, formatPoints, parseBest, recordBest, serializeBest, topicBest } from '../src/quiz/scores';
import { FIND_DWELL, QuizSession, shortDesc, type QuizHost, type QuizResults, type QuizView } from '../src/quiz/session';
import { surveyNow, type SurveyResult, type SurveyView } from '../src/quiz/survey';
import { AimSelector } from '../src/ui/aim';
import { describeRegion, distanceToBody, isFarFromBody } from '../src/ui/format';
import { DOCUMENTED_CODES, QUIZ_KEYS, UI_KEYS } from '../src/ui/keys';
import { pointsText, resultTitle, scoreText } from '../src/ui/quiz';
import { Narration, cardSpeech, poiSpeech } from '../src/tours/narration';
import type { Narrator } from '../src/tours/narrator';

// ───────────────────────────── names ─────────────────────────────

describe('quiz names', () => {
  it('base names drop the parenthetical part', () => {
    expect(baseName('Печень (левая доля)')).toBe('печень');
    expect(baseName('Склера (белочная оболочка)')).toBe('склера');
    expect(baseName('Жёлчный пузырь')).toBe('желчный пузырь');
  });

  it('generic words do not make names confusable', () => {
    expect(stems('Левая общая сонная артерия')).toEqual(['сонна']);
    expect(confusable('Бедренная кость', 'Плечевая кость')).toBe(false);
    expect(confusable('Трахея', 'Пищевод')).toBe(false);
    expect(confusable('Лобная кость', 'Теменная кость')).toBe(false);
  });

  it('left / right, part / whole, region / organ are confusable', () => {
    expect(confusable('Правый желудочек', 'Левый желудочек')).toBe(true);
    expect(confusable('Правое предсердие', 'Левое предсердие')).toBe(true);
    expect(confusable('Левая общая сонная артерия', 'Правая общая сонная артерия')).toBe(true);
    expect(confusable('Область ключицы', 'Ключица')).toBe(true);
    expect(confusable('Печень', 'Печень (левая доля)')).toBe(true);
    expect(confusable('Мягкое нёбо', 'Мягкое нёбо и язычок')).toBe(true);
    expect(confusable('Наружный нос', 'Преддверие носа')).toBe(true);
    expect(confusable('Надплечье (трапециевидная мышца)', 'Трапециевидная мышца')).toBe(true);
    expect(confusable('Верхняя доля правого лёгкого', 'Нижняя доля левого лёгкого')).toBe(true);
  });

  it('key patterns', () => {
    const all = ['skel_rib_1', 'skel_rib_12', 'skel_ribcage_x', 'nerv_optic_recess', 'nerv_third_ventricle'];
    expect([...matchKeys(['skel_rib_*'], all)]).toEqual(['skel_rib_1', 'skel_rib_12']);
    expect([...matchKeys(['nerv_*_recess', 'missing'], all)]).toEqual(['nerv_optic_recess']);
  });
});

// ───────────────────────────── facts ─────────────────────────────

describe('quiz facts (hand-written)', () => {
  it('about 40+ questions, every topic but «все системы» has some', () => {
    expect(QUIZ_FACTS.length).toBeGreaterThanOrEqual(40);
    for (const t of QUIZ_TOPICS) {
      if (t.id === 'all') continue;
      expect(QUIZ_FACTS.filter((f) => f.topic === t.id).length, t.id).toBeGreaterThanOrEqual(5);
    }
    expect(new Set(QUIZ_FACTS.map((f) => f.id)).size).toBe(QUIZ_FACTS.length);
  });

  it('well-formed: options, Russian text, punctuation', () => {
    for (const f of QUIZ_FACTS) {
      expect(f.q, f.id).toMatch(/^[А-ЯЁ]/);
      expect(f.q, f.id).toMatch(/\?$/);
      expect(f.why, f.id).toMatch(/^[А-ЯЁIVX]/);
      expect(f.why, f.id).toMatch(/[.!»)]$/);
      for (const t of [f.q, f.why, ...f.options]) {
        // no Latin look-alike letters (Roman numerals of vertebrae / pairs of nerves allowed)
        expect(t.replace(/\b[IVXL]+\b/g, ''), f.id).not.toMatch(/[A-Za-z]/);
        expect(t, f.id).not.toMatch(/\s{2}|\s[,.?]/);
      }
      if (f.options.length === 2) {
        // true / false: the two fixed options
        expect([...f.options].sort(), f.id).toEqual([...TF_OPTIONS].sort());
        expect(f.q, f.id).toMatch(/^Верно ли, что /);
      } else {
        expect(f.options.length, f.id).toBe(4);
        expect(new Set(f.options.map((o) => o.toLowerCase())).size, f.id).toBe(4);
      }
    }
  });
});

// ───────────────────────────── scores ─────────────────────────────

describe('quiz best results (storage)', () => {
  it('parses malformed data without throwing', () => {
    for (const raw of [null, undefined, '', 'null', 'not json', '[]', '{"best":[]}', '{"best":"x"}', '{"v":1}', '42', '{"best":null}']) {
      expect(parseBest(raw as string | null)).toEqual({});
    }
    const t = parseBest(JSON.stringify({
      v: 1,
      best: {
        respiratory: {
          mixed: { score: 7.5, total: 10, at: 1700000000000 },
          find: { score: 11, total: 10, at: 1 }, // more than the round
          what: { score: 3.3, total: 10, at: 1 }, // not a half
          fact: { score: '8', total: 10, at: 1 }, // string
          bogus: { score: 1, total: 2, at: 1 },
        },
        cardio: { find: { score: 2, total: 0, at: 1 }, fact: { score: 5, total: 8, at: 'yesterday' } },
        unknown_topic: { mixed: { score: 1, total: 1, at: 1 } },
        skeleton: [1, 2, 3],
        nervous: { mixed: { score: -1, total: 10, at: 1 }, find: { score: 1, total: 2.5, at: 1 } },
      },
    }));
    expect(t).toEqual({
      respiratory: { mixed: { score: 7.5, total: 10, at: 1700000000000 } },
      cardio: { fact: { score: 5, total: 8, at: 0 } },
    });
  });

  it('records only a better result; topic best over modes', () => {
    let t = parseBest(null);
    let r = recordBest(t, 'cardio', 'mixed', 6, 10, 5);
    expect(r.record).toBe(true);
    expect(r.previous).toBeNull();
    t = r.table;
    r = recordBest(t, 'cardio', 'mixed', 5.5, 10, 6);
    expect(r.record).toBe(false);
    r = recordBest(t, 'cardio', 'mixed', 6, 10, 6);
    expect(r.record).toBe(false); // the same share over the same round is not a new record
    r = recordBest(t, 'cardio', 'fact', 7, 8, 7);
    t = r.table;
    expect(topicBest(t, 'cardio')).toEqual({ score: 7, total: 8, at: 7 });
    expect(better({ score: 5, total: 5, at: 0 }, { score: 10, total: 10, at: 0 })).toBe(true);
    expect(recordBest(t, 'cardio', 'mixed', 11, 10).record).toBe(false); // invalid score
    expect(parseBest(serializeBest(t))).toEqual(t);
    expect(formatPoints(7.5)).toBe('7,5');
    expect(formatPoints(3)).toBe('3');
  });

  it('BestStore re-reads before saving (another tab) and survives junk', () => {
    const mem = new Map<string, string>([[QUIZ_STORE_KEY, '{garbage']]);
    const store = { get: (k: string) => mem.get(k) ?? null, set: (k: string, v: string) => { mem.set(k, v); } };
    const b = new BestStore(store);
    expect(b.get('respiratory')).toBeNull();
    expect(b.record('respiratory', 'find', 8, 10).record).toBe(true);
    // another tab saved a better result meanwhile
    mem.set(QUIZ_STORE_KEY, serializeBest({ respiratory: { find: { score: 9, total: 10, at: 1 } } }));
    expect(b.record('respiratory', 'find', 8.5, 10).record).toBe(false);
    expect(b.get('respiratory', 'find')?.score).toBe(9);
  });

  it('UI score texts', () => {
    expect(scoreText({ score: 7.5, total: 10 })).toBe('7,5 из 10');
    expect(pointsText(0)).toBe('0 баллов');
    expect(pointsText(1)).toBe('1 балл');
    expect(pointsText(3)).toBe('3 балла');
    expect(pointsText(1.5)).toBe('1,5 балла');
    expect(resultTitle(10, 10)).toBe('Превосходно!');
    expect(resultTitle(2, 10)).toBe('Есть что повторить');
  });
});

// ───────────────────────────── the atlas ─────────────────────────────

let A: Anatomy;
let pois: Poi[];
let survey: SurveyResult;
let bank: QuizBank;

/** The label key the HUD names at a view (the HUD's own logic, fresh selector). */
function hudKeyAt(v: SurveyView): string {
  const st = new AppState();
  st.layers = { ...v.layers };
  st.xray = v.xray;
  const rt = new AnatomyRuntime(A, st);
  const d = [v.look[0] - v.pos[0], v.look[1] - v.pos[1], v.look[2] - v.pos[2]];
  const l = Math.hypot(d[0], d[1], d[2]);
  const a = probeNow(rt, { p: v.pos, dir: [d[0] / l, d[1] / l, d[2] / l], scale: v.scale, layers: st.layers, xray: st.xray });
  const region = { ...a.region, label: A.labels[a.region.lid] ?? null };
  const hit = a.aim ? { ...a.aim, label: A.labels[a.aim.lid] ?? null } : null;
  const aim = new AimSelector().update(region, hit, v.scale);
  return describeRegion(region, isFarFromBody(distanceToBody(v.pos), false), aim).label?.key ?? '';
}

beforeAll(() => {
  A = buildAnatomy(MODULES);
  pois = assignHotkeys([...BUILTIN_POIS, ...A.pois]);
  survey = surveyNow(A, pois);
  bank = new QuizBank(A.labels, pois, survey.views, survey.skin);
}, 120_000);

describe('quiz survey and bank (real atlas)', () => {
  it('fact references exist in the atlas', () => {
    const keys = new Set(A.labels.map((l) => l.key));
    for (const f of QUIZ_FACTS) if (f.ref) expect(keys.has(f.ref), `${f.id} → ${f.ref}`).toBe(true);
    for (const k of QUIZ_PLACES) expect(keys.has(k), k).toBe(true);
    for (const g of QUIZ_GROUPS) expect(matchKeys(g.members, [...keys]).size, g.id).toBeGreaterThan(0);
  });

  it('surveys every teleport point and the paths', () => {
    expect(survey.views.length).toBeGreaterThan(150);
    const fromPoi = new Set(survey.views.filter((v) => v.src.kind === 'poi').map((v) => (v.src as { poi: string }).poi));
    expect(fromPoi.size).toBeGreaterThan(pois.length * 0.6);
    expect(survey.views.some((v) => v.src.kind === 'path')).toBe(true);
    expect(survey.skin).toContain('body_forehead');
    // a teleport point's views use its own recommended layers / x-ray
    for (const v of survey.views) {
      if (v.src.kind !== 'poi') { expect(v.layers).toEqual(Object.fromEntries(LAYERS.map((l) => [l, true]))); continue; }
      const id = v.src.poi;
      const p = pois.find((x) => x.id === id)!;
      for (const l of LAYERS) expect(v.layers[l], `${id} ${l}`).toBe(p.layers?.[l] ?? true);
      expect(v.xray).toBe(!!p.xray);
    }
  });

  it('every «Найди» target is named by the HUD at its «Показать» view', () => {
    let n = 0;
    for (const t of QUIZ_TOPICS) {
      if (t.id === 'all') continue;
      for (const c of bank.findTargets(t.id)) {
        expect(c.views.length, c.name).toBeGreaterThan(0);
        const v = c.views[0];
        const key = hudKeyAt(v);
        expect(c.keys.has(key), `${t.id}: ${c.name} — HUD names «${A.labels.find((l) => l.key === key)?.name ?? key}» at ${JSON.stringify(v.src)}`).toBe(true);
        expect(QUIZ_EXCLUDE.has(key)).toBe(false);
        n++;
      }
    }
    expect(n).toBeGreaterThan(120);
  });

  it('«Что это?» questions: the HUD names the answer; options distinct, same system, not confusable', () => {
    const rand = rng(42);
    let n = 0;
    for (const t of QUIZ_TOPICS) {
      const seen = new Set<string>();
      for (const { c, view } of bank.whatViews(t.id)) {
        if (seen.has(c.id)) continue;
        seen.add(c.id);
        expect(c.keys.has(hudKeyAt(view)), `${c.name} @ ${JSON.stringify(view.src)}`).toBe(true);
        const ds = bank.distractors(c, view, rand, t.id)!;
        expect(ds, c.name).not.toBeNull();
        const names = [c.name, ...ds.map((d) => d.name)];
        expect(new Set(names.map((x) => x.toLowerCase())).size, names.join(' / ')).toBe(4);
        for (const d of ds) {
          if (t.id === 'all') expect(d.system, `${c.name} / ${d.name}`).toBe(c.system);
          else expect(d.topic, `${c.name} / ${d.name}`).toBe(c.topic);
          expect(confusable(c.name, d.name), `${c.name} / ${d.name}`).toBe(false);
          expect(bank.lookAlike(c, d, view.where === 'lumen'), `${c.name} / ${d.name}`).toBe(false);
          // the same kind: cavities for a cavity, regions of the skin for the skin
          if (view.where === 'lumen') expect(d.place, `${c.name} / ${d.name}`).toBe(true);
          else if (c.skin && view.layer === 'body') expect(d.skin, `${c.name} / ${d.name}`).toBe(true);
          else expect(d.skin && !d.inner, `${c.name} / ${d.name}`).toBe(false);
        }
        for (const a of ds) for (const b of ds) if (a !== b) expect(confusable(a.name, b.name), `${a.name} / ${b.name}`).toBe(false);
        if (view.where === 'lumen') expect([...c.keys].some((k) => QUIZ_PLACES.has(k)), c.name).toBe(true);
        n++;
      }
    }
    expect(n).toBeGreaterThan(80);
  });

  it('rounds: 10 questions per system topic, no structure twice, all kinds in a mixed round', () => {
    for (const t of QUIZ_TOPICS) {
      for (const mode of ['mixed', 'find', 'what', 'fact'] as const) {
        const qs = bank.round(t.id, mode, rng(7));
        const avail = bank.available(t.id);
        // (a topic with few structures of its own — the muscles before their layer has labels — may
        // run a question short: a fact about a structure the round already asks for is left out)
        if (mode === 'mixed') expect(qs.length, `${t.id}/${mode}`).toBeGreaterThanOrEqual(avail.find >= ROUND_SIZE ? ROUND_SIZE : 8);
        else expect(qs.length, `${t.id}/${mode}`).toBe(Math.min(ROUND_SIZE, avail[mode]));
        const concepts = qs.filter((q) => q.kind !== 'fact').map((q) => (q as { concept: Concept }).concept);
        expect(new Set(concepts.map((c) => c.id)).size, `${t.id}/${mode}`).toBe(concepts.length);
        // no two questions about overlapping label sets («Сердце» and «Левый желудочек»)
        for (const a of concepts) for (const b of concepts) if (a !== b) expect([...a.keys].some((k) => b.keys.has(k)), `${a.name} / ${b.name}`).toBe(false);
        if (mode === 'mixed') for (const k of ['find', 'what', 'fact']) expect(qs.some((q) => q.kind === k), `${t.id} ${k}`).toBe(true);
        for (const q of qs) if (q.kind !== 'find') {
          expect(q.options[q.correct]).toBeTruthy();
          expect(new Set(q.options).size).toBe(q.options.length);
        }
      }
    }
    // system topics have enough material: full «Найди» rounds, «Что это?» rounds of 8+
    for (const id of ['respiratory', 'digestive', 'cardio', 'nervous', 'sensory', 'skeleton'] as const) {
      const a = bank.available(id);
      expect(a.find, id).toBeGreaterThanOrEqual(10);
      expect(a.what, id).toBeGreaterThanOrEqual(8);
    }
    // deterministic for a seed
    const n1 = bank.round('cardio', 'mixed', rng(3)).map((q) => q.kind + (q.kind === 'fact' ? q.def.id : q.concept.id));
    const n2 = bank.round('cardio', 'mixed', rng(3)).map((q) => q.kind + (q.kind === 'fact' ? q.def.id : q.concept.id));
    expect(n1).toEqual(n2);
  });

  it('group targets accept their parts; a series is asked as the series', () => {
    const heart = bank.findTargets('cardio').find((c) => c.name === 'Сердце')!;
    expect(heart.keys.has('cardio_lv')).toBe(true);
    expect(heart.keys.has('cardio_valve_mitral')).toBe(true);
    const nasal = bank.findTargets('respiratory').find((c) => c.name === 'Носовая полость')!;
    expect(nasal.keys.has('resp_concha_inf')).toBe(true);
    expect(bank.findTargets('respiratory').filter((c) => c.name === 'Носовая полость')).toHaveLength(1);
    expect(bank.byKey.get('skel_rib_7')?.name).toBe('Ребро');
    expect(bank.byKey.get('skel_v_t5')?.name).toBe('Грудной позвонок');
    // technical labels are never asked
    for (const t of QUIZ_TOPICS) for (const c of bank.findTargets(t.id)) for (const k of QUIZ_EXCLUDE) expect(c.ref).not.toBe(k);
  });
});

// ───────────────────────────── round ─────────────────────────────

describe('quiz round', () => {
  it('scores answers, hints and skips', () => {
    const qs = bank.round('respiratory', 'mixed', rng(11));
    const r = new QuizRound('respiratory', 'mixed', qs);
    let expected = 0;
    for (let i = 0; i < qs.length; i++) {
      const q = r.current!;
      expect(r.phase).toBe('ask');
      if (q.kind === 'find') {
        expect(r.choose(0)).toBeNull(); // no options
        if (i % 2) { r.hint(); r.hint(); r.hint(); expect(r.hints).toBe(2); }
        const a = r.found()!;
        expect(a.outcome).toBe(i % 2 ? 'hinted' : 'correct');
        expected += a.points;
      } else {
        expect(r.found()).toBeNull();
        expect(r.choose(99)).toBeNull();
        const wrong = (q.correct + 1) % q.options.length;
        const a = r.choose(i % 3 === 0 ? wrong : q.correct)!;
        expect(a.outcome).toBe(i % 3 === 0 ? 'wrong' : 'correct');
        expected += a.points;
      }
      expect(r.phase).toBe('feedback');
      expect(r.choose(0)).toBeNull(); // answered already
      r.next();
    }
    expect(r.phase).toBe('done');
    expect(r.complete).toBe(true);
    expect(r.score).toBe(expected);
    expect(POINTS.hinted).toBe(0.5);
  });

  it('«Показать» counts as a hint; ending early is not a complete round', () => {
    const qs = bank.round('cardio', 'find', rng(5));
    const r = new QuizRound('cardio', 'find', qs);
    r.show();
    expect(r.found()!.points).toBe(0.5);
    r.next();
    expect(r.skip()!.outcome).toBe('skipped');
    r.next();
    r.stop();
    expect(r.phase).toBe('done');
    expect(r.complete).toBe(false);
    expect(r.answered).toBe(2);
  });
});

// ───────────────────────────── session ─────────────────────────────

function host(over: Partial<QuizHost> = {}) {
  const state = new AppState();
  const log = { teleports: [] as unknown[], toasts: [] as string[], views: [] as (QuizView | null)[], results: [] as QuizResults[], unlocks: 0 };
  let hud: LabelDef | null = null;
  let pos: [number, number, number] = [0, 1, 2];
  const h: QuizHost = {
    state, anatomy: A, pois,
    hudLabel: () => hud,
    teleportQuiet: (p) => { log.teleports.push(p); pos = [p.pos[0], p.pos[1], p.pos[2]]; },
    teleporting: () => false,
    position: () => pos,
    unlock: () => { log.unlocks++; },
    interruptTour: () => {},
    toast: (m) => log.toasts.push(m),
    onChange: (v) => log.views.push(v),
    onResults: (r) => log.results.push(r),
    ...over,
  };
  return { h, state, log, setHud: (l: LabelDef | null) => { hud = l; }, setPos: (p: [number, number, number]) => { pos = p; } };
}

describe('quiz session', () => {
  it('«Найди»: sets the layers, judges the HUD label held for the dwell time', () => {
    const t = host();
    const s = new QuizSession(t.h);
    s.bank = bank;
    expect(s.start('skeleton', 'find', rng(2))).toBe(true);
    const q = s.round!.current!;
    if (q.kind !== 'find') throw new Error('find expected');
    // the layers of its view
    for (const l of LAYERS) expect(t.state.layers[l], l).toBe(q.view.layers[l]);
    expect(t.state.xray).toBe(q.view.xray);
    // something else under the crosshair: nothing happens
    t.setHud(A.labels.find((l) => l.key === 'body_forehead')!);
    for (let i = 0; i < 20; i++) s.update(0.05);
    expect(s.round!.phase).toBe('ask');
    // the target, but only for a moment
    const target = A.labels.find((l) => l.key === q.view.key)!;
    t.setHud(target);
    s.update(FIND_DWELL * 0.5);
    t.setHud(null);
    s.update(0.05);
    expect(s.round!.phase).toBe('ask');
    // held
    t.setHud(target);
    for (let i = 0; i < 10; i++) s.update(0.06);
    expect(s.round!.phase).toBe('feedback');
    expect(s.view()!.outcome).toBe('correct');
    expect(s.view()!.why.length).toBeGreaterThan(5);
    // → next
    expect(s.key('ArrowRight')).toBe(true);
    expect(s.round!.index).toBe(1);
  });

  it('«Что это?»: teleports quietly, masks the HUD until answered; digits answer; results recorded', () => {
    const t = host();
    const s = new QuizSession(t.h);
    s.bank = bank;
    expect(s.start('sensory', 'what', rng(9))).toBe(true);
    const total = s.round!.count;
    for (let i = 0; i < total; i++) {
      const q = s.round!.current as WhatQuestion;
      expect(q.kind).toBe('what');
      expect(s.hudMasked).toBe(true);
      expect(t.log.teleports.length).toBe(i + 1);
      s.update(0.016);
      expect(s.key('Digit9')).toBe(false); // no 9th option
      expect(s.key(`Digit${q.correct + 1}`)).toBe(true);
      expect(s.hudMasked).toBe(false);
      expect(s.view()!.verdict).toBe('Верно!');
      s.next();
    }
    expect(s.round).toBeNull();
    expect(t.log.results).toHaveLength(1);
    const r = t.log.results[0];
    expect(r.score).toBe(total);
    expect(r.complete).toBe(true);
    expect(r.items.every((it) => it.ref && it.view)).toBe(true);
    expect(t.log.unlocks).toBeGreaterThan(0); // the options need the mouse
  });

  it('«Что это?»: «Вернуть вид» after flying away', () => {
    const t = host();
    const s = new QuizSession(t.h);
    s.bank = bank;
    s.start('digestive', 'what', rng(4));
    s.update(0.016);
    expect(s.view()!.canReturn).toBe(false);
    const v = (s.round!.current as WhatQuestion).view;
    t.setPos([v.pos[0] + 1, v.pos[1], v.pos[2]]);
    s.update(0.016);
    expect(s.view()!.canReturn).toBe(true);
    s.returnToView();
    s.update(0.016); // arrival
    s.update(0.016);
    expect(s.view()!.canReturn).toBe(false);
  });

  it('facts work without the survey; ending early shows the results but keeps no record', () => {
    const t = host();
    const s = new QuizSession(t.h);
    expect(s.roundSize('cardio', 'fact')).toBe(8);
    expect(s.roundSize('cardio', 'find')).toBeNull();
    expect(s.start('cardio', 'find')).toBe(false);
    expect(s.start('cardio', 'fact', rng(1))).toBe(true);
    const q = s.round!.current!;
    if (q.kind !== 'fact') throw new Error('fact expected');
    s.choose((q.correct + 1) % q.options.length);
    expect(s.view()!.verdict).toMatch(/^Неверно\. Правильный ответ: /);
    expect(s.view()!.why).toBe(q.def.why);
    s.stop();
    expect(t.log.results).toHaveLength(1);
    expect(t.log.results[0].complete).toBe(false);
    expect(t.log.results[0].record).toBe(false);
    expect(t.log.results[0].items[0].outcome).toBe('wrong');
  });

  it('short descriptions: the first sentence', () => {
    expect(shortDesc({ key: 'x', name: 'X', system: 'general', desc: 'Первая фраза. Вторая фраза.' })).toBe('Первая фраза.');
    expect(shortDesc({ key: 'x', name: 'X', system: 'general', desc: 'Около 2,5 см в диаметре. Дальше.' })).toBe('Около 2,5 см в диаметре.');
    expect(shortDesc(null)).toBe('');
  });
});

// ───────────────────────────── narration ─────────────────────────────

class StubNarrator {
  available = true;
  hasRussianVoice = true;
  spoken: string[] = [];
  cancels = 0;
  speaking = false;
  speak(text: string): void { this.spoken.push(text); this.speaking = true; }
  cancel(): void { this.cancels++; this.speaking = false; }
}

describe('narration («Озвучка»)', () => {
  const label: LabelDef = { key: 'resp_trachea', name: 'Трахея', system: 'respiratory', desc: 'Трубка длиной 10–12 см.', facts: ['16–20 хрящевых полуколец'] };

  it('texts: name, description, facts — each a sentence', () => {
    expect(cardSpeech(label)).toBe('Трахея. Трубка длиной 10–12 см. 16–20 хрящевых полуколец.');
    expect(poiSpeech({ name: 'Трахея', desc: 'Кольца хрящей видны изнутри' })).toBe('Трахея. Кольца хрящей видны изнутри.');
    expect(poiSpeech({ name: 'Обзор', desc: undefined })).toBe('Обзор.');
  });

  it('reads the card / the teleport point only when on and not during a tour; stops', () => {
    const nar = new StubNarrator();
    let on = false, touring = false;
    const n = new Narration(nar as unknown as Narrator, { enabled: () => on, touring: () => touring });
    n.card(label);
    expect(nar.spoken).toHaveLength(0); // off by default
    on = true;
    n.card(label);
    expect(nar.spoken).toEqual([cardSpeech(label)]);
    expect(n.reading).toBe('card');
    n.stop(); // movement / teleport
    expect(nar.cancels).toBe(1);
    expect(n.reading).toBeNull();
    n.stop();
    expect(nar.cancels).toBe(1); // silent already
    touring = true;
    n.poi({ name: 'Трахея', desc: 'x' });
    expect(nar.spoken).toHaveLength(1); // the tour narrates its own stops
    touring = false;
    n.poi({ name: 'Трахея', desc: 'Кольца' });
    expect(nar.spoken[1]).toBe('Трахея. Кольца.');
    n.card(null); // closing the card does not cut a teleport description
    expect(n.reading).toBe('poi');
  });

  it('the setting is saved, and adopted from the old tour switch', () => {
    const mem = new Map<string, string>();
    const ls = { getItem: (k: string) => mem.get(k) ?? null, setItem: (k: string, v: string) => { mem.set(k, v); } };
    const g = globalThis as { localStorage?: unknown };
    const prev = g.localStorage;
    g.localStorage = ls;
    try {
      let s = new AppState();
      s.load();
      expect(s.narration).toBe(false);
      mem.set('hv-tour', JSON.stringify({ speed: 1, voice: true }));
      s = new AppState();
      s.load();
      expect(s.narration).toBe(true);
      s.narration = false;
      s.save();
      s = new AppState();
      s.load();
      expect(s.narration).toBe(false); // the setting wins once saved
      mem.set('hv-settings', '{"narration":"yes"}');
      s = new AppState();
      s.load();
      expect(s.narration).toBe(true); // junk: the old switch decides
    } finally {
      g.localStorage = prev;
    }
  });
});

describe('quiz keys', () => {
  it('K and F6 are documented', () => {
    expect(DOCUMENTED_CODES as readonly string[]).toContain('KeyK');
    expect(DOCUMENTED_CODES as readonly string[]).toContain('F6');
    const caps = new Set([...UI_KEYS, ...QUIZ_KEYS].flatMap((k) => k.keys));
    for (const k of ['K', 'F6', '1–4', '→']) expect(caps.has(k), k).toBe(true);
    void (null as unknown as LayerId);
  });
});
