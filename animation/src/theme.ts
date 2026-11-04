// Colours match the paper's figures: one fixed colour per method, the original model in neutral grey.
export const C = {
  bg: '#fcfcfb',
  card: '#ffffff',
  ink: '#0b0b0b',
  muted: '#52514e',
  faint: '#e4e3df',
  line: '#c9c8c3',
  original: '#8a8984',
  sonnet: '#2a78d6',
  astra: '#eb6834',
  lora: '#1baf7a',
  full: '#eda100',
  sealed: '#e34948',
  unseen: '#6250d6',
};

export const FONT = "'Open Sans', 'Noto Sans', 'DejaVu Sans', sans-serif";

export const METHOD = {
  original: {label: 'Original TimesFM 2.5', short: 'Original', color: C.original},
  sonnet: {label: 'Claude Sonnet 5.5 edit', short: 'Sonnet 5.5 edit', color: C.sonnet},
  astra: {label: 'GPT-6 Astra edit', short: 'Astra edit', color: C.astra},
  lora: {label: 'LoRA fine-tuning', short: 'LoRA', color: C.lora},
  full: {label: 'Full fine-tuning', short: 'Full fine-tuning', color: C.full},
} as const;

export type MethodKey = keyof typeof METHOD;
