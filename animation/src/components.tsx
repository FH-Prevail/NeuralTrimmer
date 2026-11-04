import React from 'react';
import {AbsoluteFill, Easing, interpolate, useCurrentFrame} from 'remotion';
import {C, FONT} from './theme';

// Each scene's animation is designed for a base length; when the narration is longer, the scene is stretched and
// every element's timing scales with it (scale = base length / actual length).
export const SceneScale = React.createContext(1);
export const useSceneFrame = () => useCurrentFrame() * React.useContext(SceneScale);

export const ease = (frame: number, start: number, dur = 18) =>
  interpolate(frame, [start, start + dur], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.out(Easing.cubic),
  });

export const Scene: React.FC<{children: React.ReactNode}> = ({children}) => (
  <AbsoluteFill style={{backgroundColor: C.bg, fontFamily: FONT, color: C.ink, padding: '90px 120px'}}>
    {children}
  </AbsoluteFill>
);

// Appears at `start` (frames into the scene), sliding up a little.
export const FadeUp: React.FC<{start: number; children: React.ReactNode; dur?: number; style?: React.CSSProperties}> = ({
  start,
  children,
  dur = 18,
  style,
}) => {
  const f = useSceneFrame();
  const t = ease(f, start, dur);
  return <div style={{opacity: t, transform: `translateY(${(1 - t) * 24}px)`, ...style}}>{children}</div>;
};

export const Kicker: React.FC<{n: string; text: string; color?: string}> = ({n, text, color = C.sonnet}) => {
  const f = useSceneFrame();
  const t = ease(f, 0, 14);
  return (
    <div style={{display: 'flex', alignItems: 'center', gap: 16, opacity: t, marginBottom: 18}}>
      <div style={{width: 14, height: 14, borderRadius: 7, background: color}} />
      <div style={{fontSize: 28, letterSpacing: 3, textTransform: 'uppercase', color: C.muted, fontWeight: 600}}>
        {n}&nbsp;&nbsp;{text}
      </div>
    </div>
  );
};

export const Headline: React.FC<{children: React.ReactNode; start?: number; size?: number}> = ({
  children,
  start = 4,
  size = 64,
}) => (
  <FadeUp start={start}>
    <div style={{fontSize: size, fontWeight: 700, lineHeight: 1.15, maxWidth: 1600}}>{children}</div>
  </FadeUp>
);

export const Card: React.FC<{
  start: number;
  title: string;
  color?: string;
  children: React.ReactNode;
  width?: number | string;
  style?: React.CSSProperties;
}> = ({start, title, color = C.ink, children, width = '100%', style}) => (
  <FadeUp start={start} style={{width}}>
    <div
      style={{
        background: C.card,
        border: `2px solid ${C.faint}`,
        borderTop: `8px solid ${color}`,
        borderRadius: 14,
        padding: '28px 34px',
        boxShadow: '0 6px 24px rgba(0,0,0,0.05)',
        ...style,
      }}
    >
      <div style={{fontSize: 30, fontWeight: 700, color, marginBottom: 14}}>{title}</div>
      <div style={{fontSize: 30, lineHeight: 1.45, color: C.ink}}>{children}</div>
    </div>
  </FadeUp>
);

export const Bullet: React.FC<{start: number; children: React.ReactNode; color?: string; size?: number}> = ({
  start,
  children,
  color = C.ink,
  size = 34,
}) => (
  <FadeUp start={start}>
    <div style={{display: 'flex', gap: 18, alignItems: 'baseline', fontSize: size, lineHeight: 1.4, marginBottom: 14}}>
      <div style={{width: 12, height: 12, borderRadius: 6, background: color, flexShrink: 0, transform: 'translateY(-4px)'}} />
      <div>{children}</div>
    </div>
  </FadeUp>
);

// A polyline drawn progressively: t in [0, 1] is the share of the path shown.
export const partialPoints = (pts: [number, number][], t: number): [number, number][] => {
  if (t <= 0 || pts.length < 2) return pts.slice(0, 1);
  const pos = t * (pts.length - 1);
  const i = Math.floor(pos);
  const out = pts.slice(0, i + 1);
  if (i < pts.length - 1) {
    const a = pts[i];
    const b = pts[i + 1];
    const r = pos - i;
    out.push([a[0] + (b[0] - a[0]) * r, a[1] + (b[1] - a[1]) * r]);
  }
  return out;
};

export type LineSpec = {
  values: number[];
  x0: number; // index of the first value on the shared x axis
  color: string;
  start: number;
  dur?: number;
  dashed?: boolean;
  width?: number;
  label?: string;
  labelDy?: number;
};

export const LineChart: React.FC<{
  w: number;
  h: number;
  nx: number;
  yMin: number;
  yMax: number;
  lines: LineSpec[];
  divider?: number; // x index where the forecast starts
  dividerStart?: number;
  dividerLabel?: boolean;
}> = ({w, h, nx, yMin, yMax, lines, divider, dividerStart = 0, dividerLabel = true}) => {
  const f = useSceneFrame();
  const pad = {l: 20, r: 230, t: 20, b: 20};
  const X = (i: number) => pad.l + (i / (nx - 1)) * (w - pad.l - pad.r);
  const Y = (v: number) => pad.t + (1 - (v - yMin) / (yMax - yMin)) * (h - pad.t - pad.b);
  return (
    <svg width={w} height={h}>
      {[0, 0.25, 0.5, 0.75, 1].map((g) => (
        <line key={g} x1={pad.l} x2={w - pad.r} y1={pad.t + g * (h - pad.t - pad.b)} y2={pad.t + g * (h - pad.t - pad.b)}
          stroke={C.faint} strokeWidth={2} />
      ))}
      {divider !== undefined && (
        <g opacity={ease(f, dividerStart, 15)}>
          <rect x={X(divider - 0.5)} y={pad.t} width={X(nx - 1) - X(divider - 0.5) + 10} height={h - pad.t - pad.b}
            fill={C.sealed} opacity={0.06} />
          <line x1={X(divider - 0.5)} x2={X(divider - 0.5)} y1={pad.t} y2={h - pad.b} stroke={C.sealed}
            strokeWidth={3} strokeDasharray="10 8" />
          {dividerLabel && (
            <text x={X(divider - 0.5) + 14} y={h - pad.b - 16} fontSize={26} fill={C.sealed} fontWeight={600}>
              sealed 6 years
            </text>
          )}
        </g>
      )}
      {lines.map((ln, k) => {
        const t = ease(f, ln.start, ln.dur ?? 40);
        const pts = ln.values.map((v, i) => [X(ln.x0 + i), Y(v)] as [number, number]);
        const shown = partialPoints(pts, t);
        const end = shown[shown.length - 1];
        return (
          <g key={k}>
            <polyline points={shown.map((p) => p.join(',')).join(' ')} fill="none" stroke={ln.color}
              strokeWidth={ln.width ?? 6} strokeLinejoin="round" strokeLinecap="round"
              strokeDasharray={ln.dashed ? '14 12' : undefined} />
            {ln.label && t > 0.98 && (
              <text x={end[0] + 16} y={end[1] + 9 + (ln.labelDy ?? 0)} fontSize={28} fill={ln.color === C.ink ? C.ink : ln.color}
                fontWeight={700} opacity={ease(f, ln.start + (ln.dur ?? 40) - 6, 12)}>
                {ln.label}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
};

// Horizontal bar for an error reduction: grows to the right, longer is better.
export const ReductionBar: React.FC<{label: string; value: number; color: string; start: number; scale: number}> = ({
  label,
  value,
  color,
  start,
  scale,
}) => {
  const f = useSceneFrame();
  const t = ease(f, start, 30);
  const len = Math.abs(value) * scale * t;
  return (
    <div style={{display: 'flex', alignItems: 'center', height: 92, opacity: ease(f, start, 10)}}>
      <div style={{width: 300, fontSize: 32, fontWeight: 600, textAlign: 'right', paddingRight: 28}}>{label}</div>
      <div style={{height: 56, width: len, background: color, borderRadius: 6}} />
      <div style={{fontSize: 36, fontWeight: 700, marginLeft: 18, whiteSpace: 'nowrap'}}>
        {(Math.abs(value) * t).toFixed(1)} % lower
      </div>
    </div>
  );
};
