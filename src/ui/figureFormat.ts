/** Layout of public/ui/figure.bin, shared by its generator (tools/figure.ts) and the loading picture (figure.ts). */
export const FIGURE_KINDS = ['skin', 'heart', 'artery', 'vein', 'nerve'] as const;
export type FigureKind = (typeof FIGURE_KINDS)[number];

/** Range of the Uint16 coordinates (m), x / y / z of the scan space. */
export const FIGURE_BOX: readonly (readonly [number, number])[] = [[-0.6, 0.6], [-0.05, 1.95], [-0.4, 0.4]];
