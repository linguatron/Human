export const meta = {
  name: 'tour-video-review',
  description: 'Review recorded tour videos frame by frame, then verify every blocker/minor problem against the published videos',
  whenToUse: 'After recording tour videos with tools/video (README there) and running qc.py and review_prep.py',
  phases: [
    { title: 'Review', detail: 'one reviewer per group of videos: contact sheets, narration timeline, frames' },
    { title: 'Verify', detail: 'one skeptic per group with blocker/minor problems: full-resolution frames, published video' },
  ],
}

// args (paths absolute or relative to root; root must be the repository's absolute path — the agents read files
// by absolute paths):
//   { root: '/abs/path/to/repo', work: 'out/video-work', new: 'out/videos-new', old: 'out/videos',
//     groups: [['01_dyhanie', '02_put_pishchi'], ...],   // default: every video of tools/video/tours.json
//     notes: '…' }   // optional: the expected behaviour of this batch (format, camera mode), added to the context
// (GROUPS below; tests/video-tours.test.ts checks it lists them all)
const A = args || {}
if (!A.root || !A.root.startsWith('/')) throw new Error('pass args.root: the absolute path of the repository')
const ROOT = A.root.replace(/\/$/, '')
const abs = (p) => (p.startsWith('/') ? p : `${ROOT}/${p}`)
const WORK = abs(A.work || 'out/video-work')
const NEW = abs(A.new || 'out/videos-new')
const OLD = abs(A.old || 'out/videos')
const SHEETS = `${WORK}/review/sheets`
const TIMELINE = `${WORK}/review/timeline`
const SCRATCH = `${WORK}/review/frames`
const GROUPS = A.groups || [
  ['01_dyhanie', '02_put_pishchi'],
  ['03_sluh', '04_serdce_malyi_krug', '09_venechnye_arterii'],
  ['05_bolshoi_krug', '06_likvor'],
  ['07_glaz', '08_kishechnik'],
]

const CONTEXT = `
Project: a Russian educational 3D human-body explorer (Three.js). Each "tour" (экскурсия) flies the camera through the body and stops at structures; a narrator reads each stop. The tour videos were just recorded with tools/video: the app rendered in simulated time at 30 fps, 1280×720, with burned-in overlays and the app's own narration recordings. Your job is QC of the new videos before they replace the published ones.

Files (read-only; do NOT modify or delete anything under ${NEW} or ${OLD}; write scratch files only under ${SCRATCH}/ — create it first with mkdir -p):
- New videos: ${NEW}/<name>.mp4
- Contact sheets of each new video: ${SHEETS}/<name>_NN.jpg — 4×4 tiles, one frame every 4 s, row-major; tile i (0-based) of sheet NN shows ≈ t = ((NN−1)·16 + i)·4 seconds. View them with the Read tool (it displays images).
- Narration timeline of each new video: ${TIMELINE}/<name>.txt (video time of every narration clip and its full text; clip 0 is the intro read over the title card, then one clip per stop in order).
- Black/freeze detection of the new videos: ${WORK}/review/detect.txt
- The currently published videos of the same tours (for comparing the visuals; their pacing may differ): ${OLD}/<name>.mp4 (may be missing for a new tour).
- ffmpeg/ffprobe are available (no drawtext filter). To look closer, extract frames, e.g. ffmpeg -v error -ss 37.0 -i ${NEW}/<name>.mp4 -frames:v 1 ${SCRATCH}/<name>_37.jpg (or several with -vf fps=2,scale=640:-1,tile=4x2).

Expected behaviour (NOT problems):
- Intro: a title card («ПУТЕШЕСТВИЕ ПО ТЕЛУ ЧЕЛОВЕКА · ЭКСКУРСИЯ», the tour title and intro text) over a still first view while clip 0 plays.
- At each stop the camera holds (nearly) still while the stop is narrated; a caption box at the bottom shows «ОСТАНОВКА N ИЗ M», the structure title and the stop text (long text is cut to 5 lines with «…»); it fades in when the narration starts and out ≈1.2 s after it ends. Between stops the camera flies, the caption is gone.
- Top-left badge: tour title and «Остановка N из M» at a stop or «Далее: <next>» while flying.
- Teleports may fade briefly through black; dark body cavities (mouth, nasal passages) can be very dark; interiors of vessels/organs are reddish; microscopic scenes (alveoli, cells, villi) look abstract.
- Outro: ≈2.5 s at the end fading to black with «Конец экскурсии «<title>»».
- Long silent flights between stops are normal (the tour flies a long path); e.g. the intestine tour has a ≈65 s flight through the small intestine.

Report as problems only things a viewer would notice as wrong: black/garbage/corrupted frames outside the expected fades; missing or half-built geometry (holes, popping chunks, empty void where an organ should be); camera stuck inside a wall or seeing nothing recognisable for a long time; a caption whose title/stop number does not match the clip being narrated at that time (use the timeline); caption visible during a flight long after narration ended, or missing while a stop is narrated; badge wrong; title card or outro missing/garbled; video ending abruptly; visibly worse than the published video at the same place. Be specific: video, time (s), what is visible, why it is wrong, severity: blocker (must re-record), minor (noticeable but acceptable), cosmetic.${A.notes ? `

Notes for THIS batch (they override the expected behaviour above where they differ):
${A.notes}` : ''}`

const REVIEW_SCHEMA = {
  type: 'object',
  properties: {
    videos: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          name: { type: 'string' },
          verdict: { type: 'string', enum: ['ok', 'minor issues', 'needs re-record'] },
          checked: { type: 'string', description: 'what you looked at (sheets, extracted frames, comparisons)' },
          issues: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                t: { type: 'number', description: 'video time in seconds' },
                severity: { type: 'string', enum: ['blocker', 'minor', 'cosmetic'] },
                description: { type: 'string' },
                evidence: { type: 'string', description: 'frame files you extracted / sheet tiles' },
              },
              required: ['t', 'severity', 'description', 'evidence'],
            },
          },
        },
        required: ['name', 'verdict', 'checked', 'issues'],
      },
    },
  },
  required: ['videos'],
}

const VERIFY_SCHEMA = {
  type: 'object',
  properties: {
    results: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          name: { type: 'string' },
          t: { type: 'number' },
          real: { type: 'boolean', description: 'true only if the problem is real and not expected behaviour' },
          severity: { type: 'string', enum: ['blocker', 'minor', 'cosmetic', 'none'] },
          also_in_old_video: { type: 'boolean', description: 'the same thing is visible at the corresponding place of the published video' },
          reasoning: { type: 'string' },
        },
        required: ['name', 't', 'real', 'severity', 'also_in_old_video', 'reasoning'],
      },
    },
  },
  required: ['results'],
}

const results = await pipeline(
  GROUPS,
  (names) => agent(
    `${CONTEXT}\n\nReview these videos completely: ${names.map((n) => n + '.mp4').join(', ')}.\nFor each: read the timeline file, view EVERY contact sheet of the video, check the intro title card, every stop (caption title and «ОСТАНОВКА N ИЗ M» match the clip narrated then), the flights between stops and the outro. Extract full-resolution frames wherever a tile looks suspicious, and compare with the published video at the corresponding place when in doubt. Also extract and look at a frame in the middle of every narration clip (timeline) to confirm the caption matches.`,
    { label: `review:${names.join('+')}`, phase: 'Review', schema: REVIEW_SCHEMA },
  ),
  (rev, names) => {
    if (!rev) return { names, review: null, verify: null }
    const issues = rev.videos.flatMap((v) => v.issues.filter((x) => x.severity !== 'cosmetic').map((x) => ({ name: v.name, ...x })))
    if (!issues.length) return { names, review: rev, verify: { results: [] } }
    return agent(
      `${CONTEXT}\n\nAnother reviewer reported the problems below. Act as a skeptic: for each one, extract full-resolution frames around the time (±2 s, several frames) from the NEW video, look at the corresponding place of the published video, check the timeline, and decide whether it is a real defect or expected behaviour / a misreading of the sheet. Default to real=false when the evidence does not clearly show a defect.\n\nReported problems:\n${JSON.stringify(issues, null, 1)}`,
      { label: `verify:${names.join('+')}`, phase: 'Verify', schema: VERIFY_SCHEMA },
    ).then((verify) => ({ names, review: rev, verify }))
  },
)

return results
