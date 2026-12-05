/** Registry of all anatomy modules (order does not matter). */
import type { AnatomyModule } from '../types';
import { bodyModule } from './body';
import { respiratoryModule } from './respiratory';
import { digestiveModule } from './digestive';
import { cardioModule } from './cardio';
import { skeletonModule } from './skeleton';
import { nervousModule } from './nervous';
import { earModule } from './ear';
import { eyeModule } from './eye';
import { musclesModule } from './muscles';
import { lymphaticModule } from './lymphatic';
import { endocrineModule } from './endocrine';

export const MODULES: AnatomyModule[] = [
  bodyModule,
  respiratoryModule,
  digestiveModule,
  cardioModule,
  skeletonModule,
  nervousModule,
  earModule,
  eyeModule,
  musclesModule,
  lymphaticModule,
  endocrineModule,
];
