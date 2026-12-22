/**
 * Guided tours («Экскурсии»): an autopilot flies validated paths (PathDef in the anatomy modules)
 * and halts at stops with a short narration; the structure card of each stop comes from its
 * LabelDef. Resolved against the built anatomy by src/tours/route.ts, flown by src/tours/player.ts.
 *
 * Anchors are robust to edits of the anatomy: a stop is normally placed where the path ENTERS the
 * cavity with a given label (`{ label, offset }`, searched forward from the previous stop), not at a
 * point index. `'join'` starts a path at its point nearest to where the previous segment ended
 * (two paths meeting in a chamber). Every tour is checked by tests/tours.test.ts against the real
 * anatomy (all anchors resolve, stops in order, labels exist, paths are in free space).
 */
import type { SystemId } from '../anatomy/types';

/** Where on a path: see the file comment. Offsets and arc lengths are in metres. */
export type TourAnchor =
  | 'start'
  | 'end'
  | 'join'
  | { label: string; offset?: number }
  | { index: number; offset?: number }
  | { s: number }
  | { frac: number };

/**
 * Where the camera looks while holding at a stop (path segments; default: along the path):
 *   { poi }    the look point of a teleport point (curated views: valves, the ossicles, a cusp…);
 *   { ahead }  the path point this many metres past the stop (negative: back along the path);
 *   { point }  a world point (m) — prefer the other two, they follow edits of the anatomy.
 */
export type TourLook = { poi: string } | { ahead: number } | { point: readonly [number, number, number] };

export interface TourStop {
  /** Where the autopilot halts (path segments; ignored on view segments). */
  at?: TourAnchor;
  /** Where to look while holding at the stop (path segments; ignored on view segments). */
  look?: TourLook;
  /** LabelDef key of the structure the stop is about (title, system and card). */
  label: string;
  /** Narration: 1–3 sentences in Russian, specific to the tour. */
  text: string;
}

export interface TourPathSegment {
  kind: 'path';
  /** PathDef id (or the id of `points`). */
  path: string;
  /**
   * The segment's own path (m), instead of a PathDef of the anatomy: a branch no module has a path for (checked
   * for free space by tests/tours.test.ts like every path). `path` is then its id, unique among the paths.
   */
  points?: readonly (readonly [number, number, number])[];
  from?: TourAnchor;
  to?: TourAnchor;
  /** Speed multiplier of this segment (default 1). */
  speed?: number;
  /** Shown while flying the segment (default: the path's own name). */
  title?: string;
  stops: TourStop[];
}

/** A teleport (with a fade) to a teleport point, optionally with one stop there. */
export interface TourViewSegment {
  kind: 'view';
  /** Poi id (module or built-in). */
  poi: string;
  title?: string;
  stop?: TourStop;
}

export type TourSegment = TourPathSegment | TourViewSegment;

export interface TourDef {
  id: string;
  title: string;
  /** One line for the list. */
  short: string;
  /** 2–3 sentences shown before the start. */
  intro: string;
  /**
   * Videos only (tools/video): the opening line over the first flight, ≤ 10 s of speech — a question or a concrete
   * promise of the route, read instead of «title. intro» (the title is on screen). Without it the video reads that.
   */
  hook?: string;
  /** Videos only: the closing line after the last stop, ≤ 12 s — the answer to the hook and the next tour. */
  outro?: string;
  /**
   * Videos only (TourPlayer.cinema): the teleport point of the establishing shot — the video opens there and the
   * camera flies in to the first segment without a cut (e.g. from the face into the nostril).
   */
  opening?: string;
  /** Organ system (accent colour). */
  system: SystemId;
  segments: TourSegment[];
}

export const TOURS: TourDef[] = [
  {
    id: 'breath',
    title: 'Дыхание: от ноздри до альвеол',
    short: 'Нос, глотка, гортань, трахея и бронхи — путь вдоха',
    intro: 'Проделаем путь, который за сутки проходят 10–12 тысяч литров воздуха: через левую ноздрю в носовую полость, '
      + 'глотку и гортань, по трахее и правому бронху — до альвеол, где кислород переходит в кровь. Маршрут длиной около 50 см.',
    hook: 'Куда попадает воздух после вдоха? Пролетим с ним около 50 см дыхательных путей — от ноздри до альвеол, где кислород уходит в кровь.',
    outro: 'Вот и весь путь: нос очищает и согревает воздух, гортань охраняет вход, бронхи разводят его по лёгким, '
      + 'а в альвеолах кислород уходит в кровь. В следующей экскурсии — путь пищи.',
    opening: 'outside_face',
    system: 'respiratory',
    segments: [
      {
        kind: 'path', path: 'resp_nose_to_alveoli', title: 'Дыхательные пути',
        // ends at stop 4: the path passes 7 mm in front of the laryngeal inlet and sees it only edge-on,
        // so the epiglottis and the inlet get a view of their own (stop 5)
        to: { label: 'resp_oropharynx', offset: 0.009 },
        stops: [
          // look: the internal nasal valve (NOSE.valve) in the middle of the frame
          { at: { label: 'resp_nasal_vestibule', offset: 0.008 }, look: { point: [0.0072, 1.6005, 0.0955] }, label: 'resp_nasal_vestibule',
            text: 'Мы в левой ноздре. Оно выстлано кожей, и в живом носу на ней растут жёсткие волоски-вибриссы — первый фильтр от крупной пыли. Впереди носовой клапан — самое узкое место носовых путей.' },
          // just past the valve, looking back and up along the lateral wall: the front ends of the inferior,
          // middle and superior conchae stacked above the floor, the septum on the left
          { at: { label: 'resp_nasal_cavity', offset: 0.004 }, look: { point: [0.0100, 1.6095, 0.0700] }, label: 'resp_concha_inf',
            text: 'Это самая крупная из трёх носовых раковин — костных выступов, покрытых слизистой. Раковины закручивают поток, а густая сеть сосудов слизистой согревает и увлажняет воздух, прежде чем он попадёт в лёгкие.' },
          // at the front of the nasopharynx, just behind the choanal frame (nose.ts CHOANA); look: between the two
          // tubal orifices (≈ AIRWAY.nasopharynx, shifted towards the camera's side of the midline): both
          // orifices with their tori and the pharyngeal tonsil
          { at: { label: 'resp_nasopharynx', offset: 0.0 }, look: { point: [0.003, 1.598, 0.010] }, label: 'resp_nasopharynx',
            text: 'Здесь воздух поворачивает вниз. На её боковых стенках открываются слуховые трубы, соединяющие глотку со средним ухом, — поэтому насморк нередко «отдаётся» в уши.' },
          // look forward through the fauces into the mouth (uvula, tonsils, tongue, teeth)
          { at: 'end', look: { poi: 'resp_tour_oropharynx' }, label: 'resp_oropharynx',
            text: 'Это перекрёсток дыхательного и пищеварительного путей: спереди открывается рот. Ниже пути расходятся: воздух идёт вперёд, в гортань, а пища — назад, в пищевод.' },
        ],
      },
      {
        // from the back wall of the laryngopharynx: the free edge of the epiglottis above, the inlet below it
        kind: 'view', poi: 'resp_tour_epiglottis',
        stop: { label: 'resp_epiglottis',
          text: 'Перед нами вход в гортань, а над ним — надгортанник. При глотании гортань поднимается, и надгортанник прикрывает вход, чтобы пища не попала в дыхательные пути.' },
      },
      {
        kind: 'path', path: 'resp_nose_to_alveoli', title: 'Дыхательные пути',
        from: { label: 'resp_laryngopharynx', offset: 0.002 },
        // ends in a small bronchus 3 mm before the branch of the terminal bronchiole that leads to the sac of the
        // micro view (bronchi.ts TOUR_SAC; the path itself goes on to another sac)
        to: { label: 'resp_bronchus_small', offset: 0.025 },
        stops: [
          // in the vestibule ≈ 2 cm above the rima: both vocal folds and the glottis whole
          { at: { label: 'resp_subglottis', offset: -0.022 }, look: { poi: 'resp_larynx' }, label: 'resp_vocal_folds',
            text: 'Они внизу, а щель между ними — самое узкое место гортани. При дыхании складки разведены, а при речи смыкаются и колеблются выдыхаемым воздухом, рождая голос.' },
          { at: { label: 'resp_trachea', offset: 0.02 }, label: 'resp_trachea',
            text: 'Это прямая трубка длиной 10–12 см. Кольцевые выступы стенки — хрящевые полукольца: они держат просвет открытым при любом движении шеи. Сзади, где хряща нет, к трахее прилежит пищевод.' },
          { at: { label: 'resp_carina' }, label: 'resp_carina',
            text: 'Развилка трахеи на уровне IV–V грудных позвонков: впереди острый гребень — киль, по сторонам устья главных бронхов. Мы свернём направо: правый бронх короче, шире и идёт круче, поэтому вдохнутые предметы чаще попадают именно в него.' },
          // end of the intermediate bronchus: the fork into the middle- and lower-lobe bronchi
          { at: { label: 'resp_bronchus_lobar', offset: -0.010 }, look: { ahead: 0.0075 }, label: 'resp_bronchus_lobar',
            text: 'Бронхиальное дерево ветвится: главный бронх, долевые — по одному на каждую долю лёгкого, сегментарные и всё более мелкие. От трахеи до альвеол — около 23 поколений ветвлений.' },
        ],
      },
      {
        // the branch into the sac of the micro view: on along the small bronchus, into its terminal bronchiole and
        // up to the mouth of the sac (found through the free space of the anatomy, smoothed; ≥ 0.65 mm clear), so
        // the video flies on into the micro view without a cut
        kind: 'path', path: 'resp_tour_sac_branch', title: 'Дыхательные пути', from: 'join',
        points: [
          [-0.042857, 1.280778, -0.034874], [-0.043027, 1.280442, -0.035203], [-0.043197, 1.280106, -0.035532],
          [-0.043389, 1.279751, -0.035824], [-0.043611, 1.279330, -0.035956], [-0.043856, 1.278898, -0.035923],
          [-0.044100, 1.278482, -0.035793], [-0.044339, 1.278082, -0.035614], [-0.044578, 1.277708, -0.035384],
          [-0.044814, 1.277332, -0.035154], [-0.045038, 1.276963, -0.034900], [-0.045268, 1.276593, -0.034655],
          [-0.045493, 1.276214, -0.034421], [-0.045709, 1.275844, -0.034164], [-0.045948, 1.275475, -0.033927],
          [-0.046172, 1.275113, -0.033666], [-0.046407, 1.274737, -0.033436], [-0.046627, 1.274367, -0.033182],
          [-0.046804, 1.273954, -0.032968], [-0.046867, 1.273483, -0.032816], [-0.046829, 1.273000, -0.032701],
          [-0.046667, 1.272531, -0.032660], [-0.046539, 1.272247, -0.032656]
        ],
        stops: [
          { at: { label: 'resp_bronchiole_terminal', offset: 0.0015 }, label: 'resp_bronchiole',
            text: 'Хряща в их стенке уже нет, просвет регулирует кольцевая гладкая мышца — её спазм вызывает приступ астмы. Воздух здесь почти останавливается, и дальше кислород движется в основном диффузией.' },
        ],
      },
      {
        // inside an alveolar sac, observer ≈ 0.1 mm: the alveoli as cups on its wall, the duct above
        kind: 'view', poi: 'micro_alveoli',
        stop: { label: 'resp_alveoli',
          text: 'Конец пути — ацинус, гроздь альвеол. Через их стенку тоньше микрометра кислород уходит в кровь капилляров, а углекислый газ — обратно.' },
      },
    ],
  },
  {
    id: 'food',
    title: 'Путь пищи: ото рта до кишки',
    short: 'Рот, зев, глотка, пищевод, желудок и двенадцатиперстная кишка',
    intro: 'Проследим путь куска пищи: через ротовую щель в полость рта, зев и глотку — позади гортани, затем по пищеводу сквозь '
      + 'диафрагму в желудок и через привратник — в двенадцатиперстную кишку, где пищеварение продолжают жёлчь и сок поджелудочной железы.',
    hook: 'Куда уходит еда после глотка? Пролетим с ней почти метр пищеварительного тракта — ото рта через пищевод и желудок до тонкой кишки.',
    outro: 'Вот и весь путь: рот пережёвывает пищу, пищевод проводит её вниз, желудок перетирает в химус, '
      + 'а тонкая кишка переваривает и всасывает. В следующей экскурсии — как мы слышим.',
    opening: 'outside_face',
    system: 'digestive',
    segments: [
      {
        kind: 'path', path: 'dig_mouth_esophagus', title: 'Полость рта и глотка',
        stops: [
          { at: { label: 'dig_mouth_opening', offset: 0.003 }, label: 'dig_mouth_opening',
            text: 'Это вход в пищеварительный тракт. Губы захватывают и удерживают пищу, а круговая мышца рта смыкает их, пока мы жуём.' },
          { at: { label: 'dig_oral_cavity', offset: 0.02 }, label: 'dig_tongue',
            text: 'Мы в полости рта. Внизу спинка языка с тысячами сосочков, по бокам зубы, сверху нёбо. Здесь пища пережёвывается и смачивается слюной, а её фермент амилаза уже начинает расщеплять крахмал.' },
          { at: { label: 'dig_fauces', offset: 0.004 }, look: { point: [0, 1.552, 0.017] }, label: 'dig_fauces',
            text: 'Это ворота в глотку: сверху мягкое нёбо с язычком, по бокам нёбные дужки с миндалинами. Когда пищевой комок касается корня языка, запускается глотательный рефлекс — дальше глотание идёт без участия воли.' },
          { at: { label: 'resp_oropharynx', offset: 0.0007 }, look: { poi: 'dig_tour_oropharynx' }, label: 'resp_oropharynx',
            text: 'Это перекрёсток путей пищи и воздуха. При глотании мягкое нёбо отгораживает носоглотку, гортань поднимается, а надгортанник у корня языка (он остался под нами) прикрывает её вход — дыхание на мгновение останавливается.' },
          { at: { label: 'resp_laryngopharynx', offset: 0.001 }, look: { poi: 'dig_tour_laryngopharynx' }, label: 'resp_laryngopharynx',
            text: 'Она лежит позади гортани. Прямо перед нами — вход в гортань, а пища идёт мимо: по грушевидным карманам по бокам от него и позади гортани, над пластинкой перстневидного хряща. В карманах иногда застревают мелкие рыбьи кости.' },
          { at: { label: 'dig_esophagus', offset: 0.006 }, label: 'dig_esophagus',
            text: 'Он начинается позади перстневидного хряща, на уровне VI шейного позвонка. Верхний пищеводный сфинктер в покое сомкнут и открывается только при глотании — здесь он показан раскрытым; дальше комок проталкивает волна сокращений — перистальтика.' },
        ],
      },
      // down the oesophagus to 12 mm above the level of the left atrium; the atrium is shown through the X-ray
      // wall (view, 2.5 mm behind the axis at the atrium's level), then the flight goes on 12 mm below it: the
      // video camera (cinema.ts) passes through the view point on a gentle diagonal instead of going out to it
      // and back to the same point (a hairpin turn)
      {
        kind: 'path', path: 'dig_esophagus_stomach', from: 'join', to: { label: 'dig_cardia', offset: -0.125 }, title: 'Пищевод и желудок',
        stops: [],
      },
      {
        kind: 'view', poi: 'dig_tour_esophagus_la', title: 'Пищевод и желудок',
        stop: { label: 'cardio_la',
          text: 'Пищевод проходит позади сердца: прямо впереди, за его стенкой, — предсердие с впадающими в него лёгочными венами. Эта близость позволяет осматривать сердце ультразвуковым датчиком, введённым в пищевод.' },
      },
      {
        kind: 'path', path: 'dig_esophagus_stomach', from: { label: 'dig_cardia', offset: -0.101 }, title: 'Пищевод и желудок',
        stops: [
          { at: { label: 'dig_cardia', offset: 0.004 }, label: 'dig_cardia',
            text: 'Пищевод прошёл сквозь отверстие в диафрагме, и мы входим в желудок через кардию. Нижний пищеводный сфинктер пропускает пищу только вниз; когда он слабеет, кислота забрасывается обратно — возникает изжога.' },
          { at: { label: 'dig_stomach_body', offset: 0.03 }, label: 'dig_stomach_body',
            text: 'Это самая просторная часть желудка, и наблюдатель заметно вырос. Железы стенки выделяют соляную кислоту и пепсин, который начинает переваривать белки, а слой слизи защищает саму стенку.' },
          { at: { label: 'dig_antrum', offset: 0.02 }, label: 'dig_antrum',
            text: 'Волны сокращений — около трёх в минуту — перетирают здесь пищу с желудочным соком в жидкую кашицу, химус, и подталкивают её к выходу.' },
          { at: { label: 'dig_pylorus', offset: 0.004 }, label: 'dig_pylorus',
            text: 'Это кольцо гладкой мышцы на выходе из желудка. Он пропускает химус в кишку маленькими порциями; смешанная пища остаётся в желудке в среднем 2–4 часа.' },
        ],
      },
      {
        kind: 'path', path: 'dig_duodenum_ileum', from: 'join', to: { label: 'dig_jejunum', offset: 0.05 },
        title: 'Двенадцатиперстная кишка',
        stops: [
          { at: { label: 'dig_duodenum', offset: 0.055 }, look: { poi: 'dig_duodenum' }, label: 'dig_duodenum',
            text: 'Она подковой огибает головку поджелудочной железы. На её стенке открывается большой сосочек: через него поступают жёлчь и сок поджелудочной железы — они нейтрализуют кислоту и расщепляют белки, жиры и углеводы.' },
          { at: 'end', label: 'dig_jejunum',
            text: 'Здесь всасывается большая часть питательных веществ. Дальше тянутся ещё почти три метра тонкой кишки — их можно пролететь в экскурсии «Кишечник».' },
        ],
      },
    ],
  },
  {
    id: 'hearing',
    title: 'Слух: от раковины до улитки',
    short: 'Слуховой проход, барабанная перепонка, среднее ухо, улитка и слуховая труба',
    intro: 'Звук — это колебания воздуха. Пройдём их путём: от ушной раковины по слуховому проходу к барабанной перепонке, '
      + 'через среднее ухо — в улитку, где колебания превращаются в нервные импульсы. В конце заглянем в слуховую трубу.',
    hook: 'Как колебания воздуха превращаются в то, что мы слышим? Пролетим их путём — от ушной раковины через барабанную перепонку до улитки.',
    outro: 'Вот и весь путь: раковина собирает звук, перепонка и косточки усиливают колебания, '
      + 'а улитка превращает их в нервные импульсы. В следующей экскурсии — малый круг кровообращения.',
    system: 'sensory',
    segments: [
      {
        kind: 'view', poi: 'ear_outside', title: 'Ушная раковина',
        stop: { label: 'ear_auricle',
          text: 'Ушная раковина — хрящевая воронка, собирающая звук. Её завитки по-разному отражают звуки, пришедшие сверху и снизу, и по этим отличиям мозг определяет, откуда пришёл звук.' },
      },
      {
        kind: 'path', path: 'ear_canal_to_cochlea', title: 'Наружное, среднее и внутреннее ухо', speed: 0.8,
        // the flight ends in the basal turn: further on the canal is a featureless tube with a blind end
        to: { label: 'ear_cochlea', offset: 0.006 },
        stops: [
          { at: { label: 'ear_canal', offset: 0.004 }, label: 'ear_canal',
            text: 'Слуховой проход — изогнутый канал длиной около 2,5 см. Он не только проводит звук, но и резонирует, усиливая частоты 2–4 кГц, к которым наш слух особенно чувствителен.' },
          { at: { label: 'ear_tympanic', offset: -0.011 }, look: { poi: 'ear_eardrum' }, label: 'ear_eardrum',
            text: 'Впереди барабанная перепонка — мембрана толщиной около 0,1 мм. Звук раскачивает её, а она передаёт колебания рукоятке молоточка. Для наблюдателя перепонка проницаема — пролетим сквозь неё.' },
          { at: { label: 'ear_tympanic', offset: 0.005 }, look: { poi: 'ear_tour_ossicles' }, label: 'ear_tympanic',
            text: 'Барабанная полость — крошечная воздушная камера среднего уха. Цепочка косточек — молоточек, наковальня и стремя — передаёт колебания от перепонки к овальному окну улитки, увеличивая их давление примерно в 20 раз.' },
          { at: { label: 'ear_round_window', offset: 0.0005 }, label: 'ear_round_window',
            text: 'Окно улитки затянуто вторичной барабанной перепонкой. Когда стремя вдавливается в овальное окно, эта мембрана выпячивается наружу — так несжимаемая жидкость улитки может двигаться.' },
          { at: { label: 'ear_cochlea', offset: 0.003 }, label: 'ear_cochlea',
            text: 'Мы внутри улитки — спирального канала, закрученного на 2¾ оборота. Вдоль него тянется кортиев орган: волосковые клетки превращают колебания жидкости в нервные импульсы.' },
        ],
      },
      {
        kind: 'view', poi: 'ear_tour_nerve', title: 'Преддверно-улитковый нерв',
        stop: { label: 'ear_vestibulocochlear_nerve',
          text: 'Основание улитки отвечает на высокие звуки, верхушка — на низкие: так улитка раскладывает звук на частоты. Сигналы волосковых клеток уходят в мозг по преддверно-улитковому нерву.' },
      },
      {
        kind: 'path', path: 'ear_eustachian', title: 'Слуховая труба',
        stops: [
          { at: { label: 'ear_eustachian', offset: 0.002 }, label: 'ear_eustachian',
            text: 'Из барабанной полости вперёд и вниз уходит слуховая труба длиной около 3,5 см. Она выравнивает давление по обе стороны перепонки — поэтому в самолёте помогает глотать или зевать.' },
          { at: 'end', label: 'resp_tubal_orifice',
            text: 'Труба открывается в носоглотку. Этим же путём инфекция из носоглотки может попасть в среднее ухо — особенно у детей: у них труба короче и лежит горизонтальнее.' },
        ],
      },
    ],
  },
  {
    id: 'heart_small',
    title: 'Сердце и малый круг',
    short: 'Полая вена, правое сердце, лёгочная артерия и лёгочная вена',
    intro: 'Венозная кровь, отдавшая тканям кислород, возвращается к сердцу по полым венам. Проследуем за ней: по нижней полой вене '
      + 'в правое предсердие, через трёхстворчатый клапан в правый желудочек и по лёгочному стволу к правому лёгкому — '
      + 'а затем по лёгочной вене в левое предсердие.',
    hook: 'Как кровь получает кислород? Пролетим с ней малый круг: через правое сердце к лёгким и обратно — в левое предсердие.',
    outro: 'Вот и весь малый круг: правое сердце гонит кровь к лёгким, там она отдаёт углекислый газ и забирает кислород, '
      + 'а лёгочные вены возвращают её в сердце.',
    system: 'cardiovascular',
    segments: [
      {
        // starts 4.5 cm before the first stop: the opening line plays over the flight up the vein
        kind: 'path', path: 'cardio_ivc', from: { label: 'cardio_ivc', offset: 0.125 }, title: 'Нижняя полая вена',
        stops: [
          { at: { label: 'cardio_ivc', offset: 0.17 }, label: 'cardio_ivc',
            text: 'Мы в нижней полой вене у печени. Кровь здесь тёмная, бедная кислородом: она собрана от ног и органов живота. Впереди — отверстие в сухожильном центре диафрагмы и сердце.' },
        ],
      },
      {
        kind: 'path', path: 'cardio_right_heart', from: 'join', title: 'Правое сердце',
        stops: [
          { at: { label: 'cardio_ra', offset: 0.004 }, label: 'cardio_ra',
            text: 'Правое предсердие собирает венозную кровь всего тела: сверху впадает верхняя полая вена, снизу — нижняя, рядом открывается венечный синус сердца. Впереди — трёхстворчатый клапан.' },
          { at: { label: 'cardio_rv', offset: -0.003 }, label: 'cardio_valve_tricuspid',
            text: 'Трёхстворчатый клапан. Когда желудочек сокращается, створки смыкаются, а сухожильные хорды, словно стропы парашюта, не дают им вывернуться в предсердие. Наблюдатель пролетает клапан насквозь.' },
          { at: { label: 'cardio_rv', offset: 0.064 }, look: { point: [0.015, 1.212, 0.068] }, label: 'cardio_rv',
            text: 'Правый желудочек. Его стенка в 2–3 раза тоньше, чем у левого: чтобы прогнать кровь через лёгкие, хватает давления около 25 мм рт. ст. Внутренняя поверхность покрыта мясистыми трабекулами.' },
          { at: { label: 'cardio_pt', offset: -0.017 }, look: { poi: 'cardio_rv' }, label: 'cardio_valve_pulmonary',
            text: 'Выход из желудочка — гладкостенный артериальный конус и клапан лёгочного ствола из трёх полулунных заслонок. Между сокращениями они не дают крови вернуться в желудочек.' },
          { at: { label: 'cardio_pt', offset: 0.045 }, look: { poi: 'cardio_pulmonary_trunk' }, label: 'cardio_pt',
            text: 'Лёгочный ствол — артерия, несущая венозную кровь: «артерия» значит «от сердца», а не «с кислородом». Под дугой аорты ствол делится на правую и левую лёгочные артерии.' },
          { at: { label: 'cardio_rpa', offset: 0.068 }, label: 'cardio_rpa',
            text: 'Правая лёгочная артерия уходит к корню правого лёгкого и ветвится вслед за бронхами до капилляров, оплетающих альвеолы. Там кровь отдаёт углекислый газ и забирает кислород.' },
        ],
      },
      {
        kind: 'path', path: 'cardio_pulmonary_veins', title: 'Лёгочная вена',
        stops: [
          { at: { label: 'cardio_pv_rs', offset: 0.005 }, label: 'cardio_pv_rs',
            text: 'Мы в правой верхней лёгочной вене: кровь в ней уже насыщена кислородом. Четыре лёгочные вены несут её в левое предсердие — так замыкается малый круг кровообращения.' },
          { at: 'end', look: { poi: 'cardio_la' }, label: 'cardio_la',
            text: 'Левое предсердие — конец малого круга. Отсюда через митральный клапан кровь пойдёт в левый желудочек и большой круг — это следующая экскурсия.' },
        ],
      },
    ],
  },
  {
    id: 'systemic',
    title: 'Большой круг: от сердца до колена',
    short: 'Левое сердце, аорта, подвздошная, бедренная и подколенная артерии',
    intro: 'Самый длинный маршрут по сосудам — около 1,3 м: из левого предсердия через левый желудочек в аорту, по её дуге и вдоль '
      + 'позвоночника вниз, через подвздошные и бедренную артерии до подколенной ямки.',
    hook: 'Как кровь добирается от сердца до ног? Пролетим с ней больше метра — через левый желудочек и аорту до подколенной ямки.',
    outro: 'Вот и весь путь: левый желудочек выбрасывает кровь в аорту, её ветви питают органы, '
      + 'а подвздошная и бедренная артерии ведут к ноге. В следующей экскурсии — желудочки мозга.',
    system: 'cardiovascular',
    segments: [
      {
        // in with the blood, along a pulmonary vein: the opening line plays over the flight into the atrium
        kind: 'path', path: 'cardio_pulmonary_veins', from: { s: 0.04 }, title: 'Лёгочная вена',
        stops: [
          { at: 'end', look: { point: [0.0190, 1.2565, 0.0120] }, label: 'cardio_la',
            text: 'Левое предсердие принимает насыщенную кислородом кровь из четырёх лёгочных вен. Прямо впереди — открытый митральный клапан из двух створок; сомкнувшись при сокращении желудочка, они выдерживают самый большой перепад давления среди клапанов сердца.' },
        ],
      },
      {
        kind: 'path', path: 'cardio_systemic', title: 'Левое сердце и аорта', speed: 1.4,
        // ends ≈ 1 cm before the popliteal bifurcation: both tibial ostia ahead, not the spur
        to: { label: 'cardio_pop_a', offset: 0.129 },
        stops: [
          // past the turn at the apex: the outflow tract with the aortic valve (left) and the mitral funnel (right)
          { at: { label: 'cardio_lv', offset: 0.071 }, look: { point: [0.014, 1.250, 0.034] }, label: 'cardio_lv',
            text: 'Левый желудочек — главный насос большого круга. Кровь разворачивается в нём почти на 180°: входит через митральный клапан и уходит вверх, к аортальному.' },
          // in the outflow tract ≈ 1.3 cm below the cusps: all three cusps inside the annulus
          { at: { label: 'cardio_aortic_root', offset: -0.013 }, look: { ahead: 0.024 }, label: 'cardio_valve_aortic',
            text: 'Аортальный клапан из трёх полулунных заслонок. Сразу над ним, в синусах аорты, начинаются коронарные артерии — первые ветви аорты, питающие само сердце.' },
          // top of the ascending aorta, looking up along the arch: brachiocephalic trunk (top), left common carotid, left subclavian
          { at: { label: 'cardio_aortic_arch', offset: -0.015 }, look: { point: [0.0135, 1.3665, 0.035] }, label: 'cardio_aortic_arch',
            text: 'Дуга аорты перекидывается через левый главный бронх. От её выпуклости вверх отходят плечеголовной ствол, левая общая сонная и левая подключичная артерии — к голове и рукам.' },
          // looking down and towards the back wall: the paired ostia of the posterior intercostal arteries
          // (VIII–X) in a column on the posterior wall, the lumen going on towards the diaphragm
          { at: { label: 'cardio_aorta_desc', offset: 0.082 }, look: { point: [0.0213, 1.264, -0.0532] }, label: 'cardio_aorta_desc',
            text: 'Грудная аорта спускается вдоль позвоночника, отдавая межрёберные артерии. Впереди — аортальное отверстие диафрагмы на уровне XII грудного позвонка.' },
          // ≈ 1.7 cm above the coeliac trunk: its ostium, the SMA and both renal arteries in one frame
          { at: { label: 'cardio_aorta_abd', offset: 0.012 }, look: { ahead: 0.024 }, label: 'cardio_aorta_abd',
            text: 'Брюшная аорта. От её передней стенки отходят чревный ствол и брыжеечные артерии к органам пищеварения, от боковых — почечные артерии: почки получают около пятой части всей крови, выбрасываемой сердцем.' },
          // end of the aorta, looking at the bifurcation: both common iliac ostia
          { at: { label: 'cardio_cia_l', offset: -0.022 }, look: { ahead: 0.02 }, label: 'cardio_cia_l',
            text: 'На уровне IV поясничного позвонка аорта делится на две общие подвздошные артерии. Мы сворачиваем в левую — к левой ноге.' },
          // the ostium of the deep femoral artery ≈ 1 cm ahead on the posterolateral wall (upper right)
          { at: { label: 'cardio_fem_a', offset: 0.03 }, label: 'cardio_fem_a',
            text: 'Под паховой связкой подвздошная артерия становится бедренной. Здесь она лежит неглубоко, и её пульс легко прощупать; через неё же врачи проводят катетеры к сердцу. Впереди — устье её самой крупной ветви, глубокой артерии бедра.' },
          { at: 'end', label: 'cardio_pop_a',
            text: 'Конец маршрута — подколенная артерия; ниже колена она делится на переднюю и заднюю большеберцовые артерии. За сутки сердце прокачивает по большому кругу около 7 тысяч литров крови.' },
        ],
      },
    ],
  },
  {
    id: 'csf',
    title: 'Ликвор: желудочки мозга',
    short: 'Боковой желудочек, III желудочек, водопровод и IV желудочек',
    intro: 'Головной мозг окружён спинномозговой жидкостью — ликвором. Её вырабатывают сосудистые сплетения желудочков, и течёт она '
      + 'по строгому маршруту. Облетим боковой желудочек, а затем пройдём путём ликвора: через межжелудочковое отверстие '
      + 'в III желудочек и по водопроводу в IV.',
    hook: 'Что омывает мозг изнутри? Пролетим путём ликвора — из бокового желудочка мозга через узкий водопровод в четвёртый желудочек.',
    outro: 'Вот и весь путь: ликвор рождается в сосудистых сплетениях, по узкому водопроводу стекает вниз, '
      + 'омывает мозг и уходит в вены. В следующей экскурсии — как устроен глаз.',
    system: 'nervous',
    segments: [
      {
        kind: 'path', path: 'nerv_lateral_ventricle_c', title: 'Боковой желудочек',
        stops: [
          { at: { label: 'nerv_lateral_ventricle', offset: 0.004 }, label: 'nerv_lateral_ventricle',
            text: 'Передний рог левого бокового желудочка. Его крышу образует мозолистое тело, а медиальную стенку — прозрачная перегородка, отделяющая этот желудочек от правого.' },
          { at: { frac: 0.45 }, label: 'nerv_lateral_ventricle',
            text: 'Центральная часть желудочка изгибается назад и вниз. Эта дуга повторяет рост полушария у зародыша: разрастаясь, оно увлекает желудочек за собой, поэтому тот C-образный.' },
          { at: 'end', label: 'nerv_hippocampus',
            text: 'Нижний (височный) рог уходит в глубину височной доли. Его дно и медиальную стенку образует гиппокамп — структура, необходимая для запоминания.' },
        ],
      },
      {
        kind: 'path', path: 'nerv_csf_route', title: 'Путь ликвора', to: { label: 'nerv_fourth_ventricle', offset: 0.004 },
        stops: [
          { at: { label: 'nerv_monro', offset: -0.002 }, label: 'nerv_monro',
            text: 'Межжелудочковое отверстие (отверстие Монро) — узкий проход из бокового желудочка в III. Через него ликвор, выработанный в боковых желудочках, оттекает вниз.' },
          { at: { label: 'nerv_third_ventricle', offset: 0.013 }, look: { poi: 'nerv_third_ventricle' }, label: 'nerv_third_ventricle',
            text: 'III желудочек — узкая вертикальная щель шириной несколько миллиметров. Его боковые стенки — таламусы, а ниже лежит гипоталамус, управляющий температурой тела, голодом и жаждой.' },
          { at: { label: 'nerv_aqueduct', offset: -0.003 }, label: 'nerv_aqueduct',
            text: 'Водопровод мозга — самое узкое место пути ликвора, диаметром всего 1–2 мм. Если он сужен, ликвор скапливается выше и развивается водянка мозга — гидроцефалия.' },
          { at: 'end', look: { point: [0, 1.6170, -0.0350] }, label: 'nerv_fourth_ventricle',
            text: 'IV желудочек между мостом, продолговатым мозгом и мозжечком. Через его отверстия ликвор выходит в подпаутинное пространство, омывает головной и спинной мозг и всасывается в венозные синусы.' },
        ],
      },
    ],
  },
  {
    id: 'eye',
    title: 'Глаз: путь луча света',
    short: 'Роговица, передняя камера, зрачок, хрусталик, стекловидное тело и сетчатка',
    intro: 'Пройдём путём луча света: сквозь роговицу и переднюю камеру, через зрачок и хрусталик, по стекловидному телу — '
      + 'к сетчатке, где свет превращается в нервный сигнал.',
    hook: 'Что происходит со светом, попавшим в глаз? Пролетим вслед за лучом — сквозь роговицу, зрачок и хрусталик до сетчатки.',
    outro: 'Вот и весь путь: роговица и хрусталик фокусируют свет, зрачок дозирует его, '
      + 'а сетчатка превращает в нервный сигнал. В следующей экскурсии — кишечник изнутри.',
    system: 'sensory',
    segments: [
      {
        // ≈ 50° to the temple: the corneal dome shows at the nasal edge of the iris
        kind: 'view', poi: 'eye_tour_outside', title: 'Глаз снаружи',
        stop: { label: 'eye_iris',
          text: 'Перед нами левый глаз. Цветное кольцо — радужка, чёрный круг в её центре — зрачок, а над ними, как часовое стекло, выгибается прозрачная роговица.' },
      },
      {
        // the cornea in profile: on the optical axis it is invisible (glass seen face-on)
        kind: 'view', poi: 'eye_tour_cornea', title: 'Роговица',
        stop: { label: 'eye_cornea',
          text: 'Роговица — главная линза глаза: на неё приходится около двух третей его преломляющей силы. В ней нет кровеносных сосудов, поэтому она прозрачна.' },
      },
      {
        // the light ray's way in: through the cornea into the anterior chamber, no halt
        kind: 'path', path: 'eye_cornea_to_retina', title: 'Внутри глаза', speed: 0.6,
        to: { label: 'eye_anterior_chamber', offset: 0.0004 },
        stops: [],
      },
      {
        // looking down across the chamber: the iris floor with the pupil, the angle, the cornea above
        kind: 'view', poi: 'eye_tour_chamber', title: 'Передняя камера',
        stop: { label: 'eye_anterior_chamber',
          text: 'Передняя камера глубиной около 3 мм заполнена водянистой влагой. Она питает роговицу и хрусталик, в которых нет сосудов.' },
      },
      {
        kind: 'path', path: 'eye_cornea_to_retina', title: 'Внутри глаза', speed: 0.6,
        from: { label: 'eye_anterior_chamber', offset: 0.0004 },
        to: { label: 'eye_lens', offset: 0 },
        stops: [
          // ≈ 2 mm in front of the iris: the pupil margin as a ring (in the pupil plane it is a red haze)
          { at: { label: 'eye_pupil', offset: -0.0018 }, label: 'eye_pupil',
            text: 'Пролетаем через зрачок. Мышцы радужки меняют его диаметр от 2 до 8 мм, как диафрагма фотоаппарата, — так глаз регулирует количество света.' },
        ],
      },
      {
        // inside the lens there is nothing to see: the lens from behind, in the ring of ciliary processes
        kind: 'view', poi: 'eye_tour_lens', title: 'Хрусталик',
        stop: { label: 'eye_lens',
          text: 'Хрусталик — эластичная линза. Когда ресничная мышца сокращается, натяжение пояска ослабевает, и хрусталик становится выпуклее — так глаз фокусируется на близких предметах.' },
      },
      {
        kind: 'path', path: 'eye_cornea_to_retina', title: 'Внутри глаза', speed: 0.6,
        from: { label: 'eye_vitreous', offset: 0.0005 },
        stops: [
          // behind the globe centre the lamp's mirror spot falls behind the camera, not on the macula;
          // the view spans the fundus from the optic disc to the macula
          { at: { label: 'eye_vitreous', offset: 0.0095 }, look: { poi: 'eye_inside' }, label: 'eye_vitreous',
            text: 'Стекловидное тело — прозрачный гель, занимающий около двух третей объёма глаза. Он поддерживает форму глазного яблока и прижимает сетчатку к его стенке.' },
          { at: 'end', label: 'eye_optic_disc',
            text: 'Впереди диск зрительного нерва: здесь около миллиона волокон сетчатки уходят из глаза в мозг. Фоторецепторов в диске нет — это слепое пятно.' },
        ],
      },
      {
        kind: 'view', poi: 'eye_retina', title: 'Сетчатка',
        stop: { label: 'eye_retina',
          text: 'Сетчатка вблизи. Изображение на ней перевёрнуто и уменьшено, а нейроны сетчатки обрабатывают сигнал ещё до мозга: сигналы примерно 120 миллионов фоторецепторов сходятся к миллиону волокон зрительного нерва.' },
      },
    ],
  },
  {
    id: 'intestine',
    title: 'Кишечник: три метра петель',
    short: 'Вся тонкая кишка и толстая кишка до заднего прохода',
    intro: 'Самый длинный отдел пищеварительного тракта. Пролетим около трёх метров тонкой кишки — от двенадцатиперстной '
      + 'через петли тощей и подвздошной, — а затем по толстой кишке от слепой до заднего прохода. Полёт ускорен; '
      + 'скорость можно изменить.',
    hook: 'Зачем кишечнику такая длина? Пролетим около трёх метров тонкой кишки, а затем всю толстую — от слепой кишки до заднего прохода.',
    outro: 'Вот и весь путь: длинная складчатая тонкая кишка переваривает пищу и всасывает питательные вещества, '
      + 'а толстая забирает воду. В следующей экскурсии — артерии, питающие само сердце.',
    system: 'digestive',
    segments: [
      {
        // starts past the pylorus: in the first centimetre the path runs 2 mm from the wall
        kind: 'path', path: 'dig_duodenum_ileum', from: { s: 0.015 }, title: 'Тонкая кишка', speed: 2.5,
        stops: [
          { at: { label: 'dig_duodenum', offset: 0.05 }, label: 'dig_duodenum',
            text: 'Двенадцатиперстная кишка: сюда поступают жёлчь и сок поджелудочной железы. Их ферменты расщепляют белки, жиры и углеводы до молекул, которые может всосать стенка кишки.' },
          { at: { label: 'dig_jejunum', offset: 0.05 }, label: 'dig_jejunum',
            text: 'Круговые складки, ворсинки и микроворсинки увеличивают поверхность всасывания примерно до 30 м². Каждую складку густо покрывают ворсинки высотой около миллиметра.' },
          { at: { label: 'dig_ileum', offset: 0.08 }, label: 'dig_ileum',
            text: 'Начало подвздошной кишки — граница с тощей условна: складки постепенно становятся ниже и реже. Здесь всасываются витамин B12 и жёлчные кислоты, а в стенке много лимфоидных бляшек.' },
        ],
      },
      {
        kind: 'path', path: 'dig_colon_anus', to: { label: 'dig_anal_canal', offset: 0.012 }, title: 'Толстая кишка', speed: 1.5,
        stops: [
          { at: { label: 'dig_cecum', offset: 0.005 }, look: { poi: 'dig_appendix' }, label: 'dig_cecum',
            text: 'Слепая кишка — начало толстой. Сюда через подвздошно-слепокишечный клапан впадает тонкая кишка, а от стенки отходит червеобразный отросток — аппендикс.' },
          { at: { label: 'dig_transverse_colon', offset: 0.05 }, label: 'dig_transverse_colon',
            text: 'Стенка собрана в выпячивания — гаустры. В толстой кишке всасываются вода и соли, и содержимое постепенно густеет.' },
          { at: { label: 'dig_sigmoid', offset: 0.03 }, label: 'dig_sigmoid',
            text: 'Сигмовидная кишка изгибается буквой S в левой подвздошной ямке и вместе с прямой кишкой служит резервуаром.' },
          { at: { label: 'dig_rectum', offset: 0.01 }, label: 'dig_rectum',
            text: 'Прямая кишка повторяет изгиб крестца. Растяжение её расширенной части — ампулы — вызывает позыв к опорожнению.' },
          { at: { label: 'dig_anal_canal', offset: 0.008 }, label: 'dig_anal_canal',
            text: 'Конец пути. Анальный канал окружён двумя сфинктерами — непроизвольным внутренним и произвольным наружным. Весь путь пищи ото рта досюда занимает в среднем 1–3 суток.' },
        ],
      },
    ],
  },
  {
    id: 'coronary',
    title: 'Венечные артерии сердца',
    short: 'Луковица аорты, левая коронарная артерия и её передняя ветвь',
    intro: 'Сердце снабжает кровью всё тело — и само нуждается в ней больше многих органов. Его кормят венечные (коронарные) артерии, '
      + 'начинающиеся сразу над аортальным клапаном. Пролетим из луковицы аорты в левую коронарную артерию и её переднюю межжелудочковую ветвь.',
    hook: 'Сердце качает кровь для всего тела — а кто кормит само сердце? Пролетим из аорты в коронарную артерию, которая питает его мышцу.',
    outro: 'Вот и весь путь: коронарные артерии отходят от аорты сразу над клапаном и питают сердечную мышцу, '
      + 'поэтому их закупорка так опасна. Это последняя экскурсия серии.',
    system: 'cardiovascular',
    segments: [
      {
        kind: 'view', poi: 'cardio_tour_heart_sulcus', title: 'Сердце снаружи',
        stop: { label: 'cardio_ant_iv_sulcus',
          text: 'Снаружи по бороздам сердца идут коронарные артерии и вены. Эта борозда — граница правого и левого желудочков: в её жировой клетчатке к верхушке спускается передняя межжелудочковая ветвь, а навстречу ей поднимается большая вена сердца.' },
      },
      {
        kind: 'view', poi: 'cardio_tour_aortic_root', title: 'Луковица аорты',
        stop: { label: 'cardio_aortic_root',
          text: 'Луковица аорты над аортальным клапаном. Коронарные артерии — первые ветви аорты. В отличие от других органов, левый желудочек получает кровь в основном при расслаблении: сокращаясь, мышца сдавливает собственные сосуды.' },
      },
      {
        kind: 'path', path: 'cardio_coronary', title: 'Левая коронарная артерия', to: { label: 'cardio_lad', offset: 0.05 },
        stops: [
          { at: { label: 'cardio_lca', offset: 0.0142 }, look: { ahead: 0.005 }, label: 'cardio_lca',
            text: 'Ствол левой коронарной артерии длиной 1–2 см. Он проходит между лёгочным стволом и ушком левого предсердия и делится на переднюю межжелудочковую и огибающую ветви.' },
          { at: { label: 'cardio_lad', offset: 0.035 }, look: { ahead: 0.005 }, label: 'cardio_lad',
            text: 'Передняя межжелудочковая ветвь спускается к верхушке сердца в одноимённой борозде. Она питает переднюю стенку левого желудочка и большую часть межжелудочковой перегородки.' },
        ],
      },
      {
        kind: 'view', poi: 'cardio_tour_lad_apex', title: 'Верхушка сердца',
        stop: { label: 'cardio_lad',
          text: 'К верхушке ветвь сужается. Если атеросклеротическая бляшка и тромб перекроют её, участок миокарда останется без кислорода и начнёт гибнуть — это инфаркт.' },
      },
    ],
  },
];
