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
//   { root: '/abs/path/to/repo', work: 'out/video-work/ru', new: 'out/videos-ru', old: 'out/videos',
//     groups: [['01_dyhanie', '02_put_pishchi'], ...],   // default: every Russian video of tools/video/tours.json; another
//                                      // language: its file names (tools/video/lang/en.json), work out/video-work/en, new out/videos-en
//     notes: '…' }   // optional: the expected behaviour of this batch (format, camera mode), added to the context
// (GROUPS below; tests/video-tours.test.ts checks it lists them all)
const A = args || {}
if (!A.root || !A.root.startsWith('/')) throw new Error('pass args.root: the absolute path of the repository')
const ROOT = A.root.replace(/\/$/, '')
const abs = (p) => (p.startsWith('/') ? p : `${ROOT}/${p}`)
const WORK = abs(A.work || 'out/video-work/ru')
const NEW = abs(A.new || 'out/videos-ru')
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
Project: an educational 3D human-body explorer (Three.js). Each "tour" flies the camera through the body and stops at structures; a narrator reads each stop. A video is put together by tools/video/compose.py (2560×1440, 60 fps) from a clean recording of the flight, the texts and the narration of its language. Your job is QC of the new videos before they are published.

Files (read-only; do NOT modify or delete anything under ${NEW} or ${OLD}; write scratch files only under ${SCRATCH}/ — create it first with mkdir -p):
- New videos: ${NEW}/<name>.mp4
- Contact sheets of each new video: ${SHEETS}/<name>_NN.jpg — 4×4 tiles, one frame every 4 s, row-major; tile i (0-based) of sheet NN shows ≈ t = ((NN−1)·16 + i)·4 seconds. View them with the Read tool (it displays images).
- Narration timeline of each new video: ${TIMELINE}/<name>.txt (video time of every narration clip and its full text: the opening line, one clip per stop in order, the closing line).
- Black/freeze detection of the new videos: ${WORK}/review/detect.txt
- The currently published videos of the same tours (for comparing the visuals; their pacing may differ): ${OLD}/<name>.mp4 (may be missing for a new tour).
- ffmpeg/ffprobe are available (no drawtext filter). To look closer, extract frames, e.g. ffmpeg -v error -ss 37.0 -i ${NEW}/<name>.mp4 -frames:v 1 ${SCRATCH}/<name>_37.jpg (or several with -vf fps=2,scale=640:-1,tile=4x2).

- Joints of the video's segments: ${WORK}/review/joins/<name>.jpg — pairs of neighbouring tiles: the last frame before a joint and the first one after it; the two must look the same.

Expected behaviour (NOT problems):
- The video opens in flight (or with a slow approach to the first stop) while the opening line is spoken; from 1 to 4 s the series kicker and the tour title are shown in the middle.
- At a stop a label with its name (top left) is shown while the narrator speaks and 1.5 s longer; «N / M» stays top right from the 4th second to the last stop. The narrated text itself is not on screen (it is in the subtitles).
- At a stop the camera stands still and the picture is slowly enlarged by up to 10 %, or (cinema tours: breathing, food, intestine) the camera creeps slowly.
- Teleports may fade briefly through black; dark body cavities (mouth, nasal passages) can be very dark; interiors of vessels/organs are reddish; microscopic scenes (alveoli, cells, villi) look abstract.
- The end: the closing line over the last stop, then 12 s of the darkened still picture without text (YouTube's end screen goes there), the last 1.5 s fade to black.
- Long silent flights between stops are normal, e.g. about two minutes through the small intestine.

Report as problems only things a viewer would notice as wrong: black/garbage/corrupted frames outside the expected fades; missing or half-built geometry (holes, popping chunks, empty void where an organ should be); camera stuck inside a wall or seeing nothing recognisable for a long time; a label or stop number that does not match the clip being narrated at that time (use the timeline); a label visible during a flight long after its narration, or missing while a stop is narrated; the title or the end missing/garbled; a jump of the picture at a joint of segments; video ending abruptly; visibly worse than the published video at the same place. Be specific: video, time (s), what is visible, why it is wrong, severity: blocker (must re-record), minor (noticeable but acceptable), cosmetic.${A.notes ? `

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
    `${CONTEXT}\n\nReview these videos completely: ${names.map((n) => n + '.mp4').join(', ')}.\nFor each: read the timeline file, view EVERY contact sheet of the video, the joints sheet, the title, every stop (label and «N / M» match the clip narrated then), the flights between stops and the end. Extract full-resolution frames wherever a tile looks suspicious, and compare with the published video at the corresponding place when in doubt. Also extract and look at a frame in the middle of every narration clip (timeline) to confirm the label matches.`,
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
