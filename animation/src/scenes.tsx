import React from 'react';
import {AbsoluteFill, random, useCurrentFrame} from 'remotion';
import {Bullet, Card, ease, FadeUp, Headline, Kicker, LineChart, ReductionBar, Scene} from './components';
import data from './data.json';
import {C, FONT, METHOD, MethodKey} from './theme';

const M = data.methods;
type EditKey = 'sonnet' | 'astra' | 'lora' | 'full';
type Edited = {crps: number; mase: number; wape: number; trend: number; dcrps: number; unseen: number; sideWorse: number;
  sideBetter: number; side: Record<string, number>; sideFlag: Record<string, number>; changed: number; rank: number;
  layers: number};
const E = data.methods as unknown as Record<EditKey, Edited>;
const fmtInt = (n: number) => n.toLocaleString('en-US');
const pct = (v: number) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(1)} %`;

// 1. Title ------------------------------------------------------------------------------------------
export const TitleScene: React.FC = () => {
  const f = useCurrentFrame();
  const cols = 32;
  const rows = 18;
  return (
    <AbsoluteFill style={{backgroundColor: C.bg, fontFamily: FONT}}>
      <svg width={1920} height={1080} style={{position: 'absolute', opacity: 0.55}}>
        {Array.from({length: cols * rows}).map((_, k) => {
          const i = k % cols;
          const j = Math.floor(k / cols);
          const chosen = random(`w${k}`) < 0.035;
          const lit = chosen ? ease(f, 20 + random(`t${k}`) * 70, 20) : 0;
          return (
            <rect key={k} x={40 + i * 58} y={40 + j * 56} width={30} height={30} rx={6}
              fill={lit > 0 ? (random(`c${k}`) < 0.5 ? C.sonnet : C.astra) : C.faint}
              opacity={0.35 + 0.65 * lit} />
          );
        })}
      </svg>
      <AbsoluteFill style={{alignItems: 'center', justifyContent: 'center', textAlign: 'center'}}>
        <FadeUp start={8}>
          <div style={{fontSize: 132, fontWeight: 800, letterSpacing: -2, color: C.ink}}>NeuralTrimmer</div>
        </FadeUp>
        <FadeUp start={26}>
          <div style={{fontSize: 46, color: C.ink, maxWidth: 1400, lineHeight: 1.3, marginTop: 10, background: 'rgba(252,252,251,0.85)', padding: '6px 20px'}}>
            Can an LLM agent repair a time series foundation model<br />by editing its weights directly?
          </div>
        </FadeUp>
        <FadeUp start={50}>
          <div style={{fontSize: 28, color: C.muted, marginTop: 40, background: 'rgba(252,252,251,0.85)', padding: '4px 16px'}}>
            Sina Mirshahi · Taha Falatouri · Patrick Brandtner · Mehran Nasseri · Zuzana Kominkova Oplatkova
          </div>
        </FadeUp>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};

// 2. Where the idea came from -----------------------------------------------------------------------
export const IdeaScene: React.FC = () => {
  const f = useCurrentFrame();
  const s = data.sparks;
  const grow = ease(f, 120, 50);
  const val = s.before + (s.after - s.before) * grow;
  return (
    <Scene>
      <Kicker n="1" text="Where the idea came from" />
      <Headline>It started with a blog post about language models</Headline>
      <div style={{display: 'flex', gap: 60, marginTop: 50}}>
        <div style={{flex: 1.1}}>
          <Card start={30} title="“Sparks of Weight-Space Programming”" color={C.unseen}>
            Takehi, Teoh, Zhang, Khattab (MIT CSAIL), November 2026
            <div style={{marginTop: 22}}>
              An LLM agent read the weights of <b>{s.model}</b>, found what made it loop endlessly on math problems,
              and edited <b>{fmtInt(s.weights)}</b> weights.
            </div>
            <div style={{marginTop: 14, color: C.muted}}>No gradient descent. No training.</div>
          </Card>
          <FadeUp start={110}>
            <div style={{marginTop: 40, fontSize: 30, color: C.muted}}>MATH-500 accuracy</div>
            <div style={{display: 'flex', alignItems: 'center', gap: 24, marginTop: 10}}>
              <div style={{height: 54, width: 600 * (val / 60), background: C.unseen, borderRadius: 6}} />
              <div style={{fontSize: 52, fontWeight: 800, whiteSpace: 'nowrap'}}>{val.toFixed(1)} %</div>
            </div>
            <div style={{fontSize: 26, color: C.muted, marginTop: 8}}>before: {s.before} % · after the edit: {s.after} %</div>
          </FadeUp>
        </div>
        <div style={{flex: 1, opacity: ease(f, 210, 20), transform: `translateX(${(1 - ease(f, 210, 20)) * 40}px)`}}>
          <div style={{fontSize: 34, color: C.muted, fontWeight: 600}}>Sina Mirshahi's question</div>
          <div style={{fontSize: 56, fontWeight: 800, lineHeight: 1.2, marginTop: 14}}>
            Does this work for a <span style={{color: C.sonnet}}>forecasting</span> model too?
          </div>
          <FadeUp start={280}>
            <div style={{fontSize: 36, lineHeight: 1.45, marginTop: 40}}>
              Let an LLM agent <b>trim and adjust</b> the weights of a time series foundation model to make it better on
              a real test set.
            </div>
            <div style={{fontSize: 36, marginTop: 24}}>
              We called it <b>NeuralTrimmer</b>.
            </div>
          </FadeUp>
        </div>
      </div>
    </Scene>
  );
};

// 3. Model and data ----------------------------------------------------------------------------------
export const ChoiceScene: React.FC = () => (
  <Scene>
    <Kicker n="2" text="The model and the data" />
    <Headline>A strong forecasting model on a test it finds hard</Headline>
    <div style={{display: 'flex', gap: 50, marginTop: 50}}>
      <Card start={25} title="The model: TimesFM 2.5 (Google)" color={C.original} width="50%">
        200 million weights, 20 transformer layers
        <br />
        Open licence (Apache-2.0)
        <br />
        Forecasts any series without training
      </Card>
      <Card start={50} title="The data: M4 Yearly (GIFT-Eval)" color={C.ink} width="50%">
        {fmtInt(data.split.series)} annual business and economic series
        <br />
        (macro, micro, industry, finance, demographic)
        <br />
        Task: forecast the next {data.split.horizon} years
      </Card>
    </div>
    <div style={{marginTop: 50}}>
      <Bullet start={110} color={C.lora}>Never seen by TimesFM 2.5 in training, so no leakage</Bullet>
      <Bullet start={150} color={C.lora}>
        Room to improve: simple exponential smoothing (AutoETS) beats it here, error (CRPS){' '}
        <b>{data.leaderboard.AutoETS.toFixed(4)}</b> against <b>{M.original.crps.toFixed(4)}</b>
      </Bullet>
      <Bullet start={190} color={C.lora}>A public leaderboard to compare against</Bullet>
    </div>
  </Scene>
);

// 4. The split ----------------------------------------------------------------------------------------
export const SplitScene: React.FC = () => {
  const f = useCurrentFrame();
  const n = 15;
  const cells = 26;
  const unseenRows = [2, 6, 11];
  return (
    <Scene>
      <Kicker n="3" text="A fair test" />
      <Headline>Two things stay hidden until the very end</Headline>
      <div style={{display: 'flex', gap: 70, marginTop: 46}}>
        <svg width={900} height={640}>
          {Array.from({length: n}).map((_, r) => {
            const len = cells - Math.floor(random(`len${r}`) * 12);
            const unseen = unseenRows.includes(r);
            const hide = unseen ? ease(f, 150 + r * 3, 15) : 0;
            return Array.from({length: len}).map((__, c) => {
              const sealed = c >= len - 6;
              const s = sealed ? ease(f, 60 + c * 2, 12) : 0;
              const base = sealed ? (s > 0.5 ? C.sealed : C.line) : C.line;
              const fill = hide > 0.5 ? C.unseen : base;
              return (
                <rect key={`${r}-${c}`} x={(cells - len + c) * 33} y={r * 42} width={27} height={30} rx={4}
                  fill={fill} opacity={hide > 0.5 ? 0.85 : sealed && s > 0.5 ? 0.95 : 0.8} />
              );
            });
          })}
        </svg>
        <div style={{flex: 1}}>
          <Bullet start={60} color={C.sealed}>
            <b>Sealed test:</b> the last {data.split.horizon} years of every series. Scored once, after everything is
            finished.
          </Bullet>
          <Bullet start={150} color={C.unseen}>
            <b>Unseen series:</b> {fmtInt(data.split.unseen)} series (20 %) hidden completely, to check that a gain
            carries over to new series.
          </Bullet>
          <Bullet start={230} color={C.line}>
            <b>Practice:</b> the other {fmtInt(data.split.practice)} series without their last {data.split.horizon}{' '}
            years. The only data the agents ever see.
          </Bullet>
        </div>
      </div>
    </Scene>
  );
};

// 5. The failure -------------------------------------------------------------------------------------
export const FailureScene: React.FC = () => {
  const e = data.example;
  const h = e.history;
  const all = [...h, ...e.actual, ...e.forecast.original];
  const yMin = Math.min(...all) * 0.92;
  const yMax = Math.max(...all) * 1.04;
  const nx = h.length + 6;
  const last = h[h.length - 1];
  return (
    <Scene>
      <Kicker n="4" text="What goes wrong" />
      <Headline>TimesFM flattens trends that keep going</Headline>
      <div style={{display: 'flex', gap: 40, marginTop: 30, alignItems: 'center'}}>
        <LineChart w={1100} h={660} nx={nx} yMin={yMin} yMax={yMax} divider={h.length} dividerStart={50}
          lines={[
            {values: h, x0: 0, color: C.ink, start: 10, dur: 45, width: 6, label: undefined},
            {values: [last, ...e.forecast.original], x0: h.length - 1, color: C.original, start: 80, dur: 40, label: 'TimesFM'},
            {values: [last, ...e.actual], x0: h.length - 1, color: C.ink, start: 160, dur: 40, dashed: true, label: 'real'},
          ]} />
        <div style={{flex: 1}}>
          <FadeUp start={20}>
            <div style={{fontSize: 28, color: C.muted}}>A real series from the test (M4 Yearly #{e.id})</div>
          </FadeUp>
          <FadeUp start={220}>
            <div style={{fontSize: 36, lineHeight: 1.45, marginTop: 30}}>
              If a series grew by <b>10 a year</b> lately, TimesFM forecasts only{' '}
              <b style={{color: C.original}}>{(10 * M.original.trend).toFixed(1)} a year</b>.
            </div>
            <div style={{fontSize: 36, lineHeight: 1.45, marginTop: 20}}>
              The real values kept growing by <b>{(10 * data.actualTrend).toFixed(1)} a year</b>.
            </div>
            <div style={{fontSize: 28, color: C.muted, marginTop: 26}}>
              Medians across all {fmtInt(data.split.series)} test series. The agents had to find this themselves.
            </div>
          </FadeUp>
        </div>
      </div>
    </Scene>
  );
};

// 6. The test ----------------------------------------------------------------------------------------
const Box: React.FC<{x: number; y: number; w: number; h: number; title: string; sub: string; color: string; start: number}> = ({
  x, y, w, h, title, sub, color, start,
}) => {
  const f = useCurrentFrame();
  const t = ease(f, start, 15);
  return (
    <div style={{position: 'absolute', left: x, top: y, width: w, height: h, opacity: t, transform: `scale(${0.95 + 0.05 * t})`,
      background: C.card, border: `3px solid ${color}`, borderRadius: 14, padding: '18px 24px', boxSizing: 'border-box'}}>
      <div style={{fontSize: 30, fontWeight: 700, color}}>{title}</div>
      <div style={{fontSize: 24, color: C.muted, marginTop: 8, lineHeight: 1.35}}>{sub}</div>
    </div>
  );
};

export const TestScene: React.FC = () => {
  const f = useCurrentFrame();
  const arrow = (start: number) => ease(f, start, 15);
  return (
    <Scene>
      <Kicker n="5" text="The experiment" />
      <Headline>The agent edits the weights, fine-tuning is the yardstick</Headline>
      <div style={{position: 'relative', height: 420, marginTop: 40}}>
        <Box x={0} y={110} w={380} h={170} title="LLM agent" sub="Claude Sonnet 5.5 or GPT-6 Astra, no tools of its own"
          color={C.sonnet} start={20} />
        <Box x={520} y={0} w={560} h={150} title="Python sandbox" sub="reads weights and practice data, writes edits; no GPU, no internet"
          color={C.ink} start={45} />
        <Box x={520} y={250} w={560} h={150} title="Forward tool (GPU)" sub="runs the edited model on practice data: only 50 runs"
          color={C.ink} start={70} />
        <svg width={1700} height={420} style={{position: 'absolute', left: 0, top: 0}}>
          <line x1={380} y1={170} x2={380 + 140 * arrow(45)} y2={170 - 95 * arrow(45)} stroke={C.muted} strokeWidth={4} />
          <line x1={380} y1={220} x2={380 + 140 * arrow(70)} y2={220 + 105 * arrow(70)} stroke={C.muted} strokeWidth={4} />
        </svg>
        <div style={{position: 'absolute', left: 1160, top: 0, width: 520}}>
          <FadeUp start={100}><div style={{fontSize: 30, fontWeight: 700, marginBottom: 14}}>Rules</div></FadeUp>
          <Bullet start={110} size={28}>No gradient descent, no training</Bullet>
          <Bullet start={125} size={28}>The model runs only through the 50 forward runs</Bullet>
          <Bullet start={140} size={28}>Only the 20 transformer layers may change</Bullet>
          <Bullet start={155} size={28}>Explain every step</Bullet>
        </div>
      </div>
      <FadeUp start={220}>
        <div style={{display: 'flex', gap: 30, marginTop: 30, alignItems: 'stretch'}}>
          {(['sonnet', 'astra', 'lora', 'full'] as MethodKey[]).map((k, i) => (
            <div key={k} style={{flex: 1, borderLeft: `10px solid ${METHOD[k].color}`, paddingLeft: 20,
              opacity: ease(f, 220 + i * 20, 15)}}>
              <div style={{fontSize: 30, fontWeight: 700}}>{METHOD[k].label}</div>
              <div style={{fontSize: 24, color: C.muted, marginTop: 6}}>
                {k === 'sonnet' ? 'via Claude Code' : k === 'astra' ? 'via Codex' : 'gradient descent, same data and layers'}
              </div>
            </div>
          ))}
        </div>
      </FadeUp>
      <FadeUp start={320}>
        <div style={{fontSize: 28, color: C.muted, marginTop: 30}}>
          Afterwards: one score on the sealed test, plus a side-effect check on 11 other datasets nobody tuned on.
        </div>
      </FadeUp>
    </Scene>
  );
};

// 7. What the agents found -----------------------------------------------------------------------------
export const FoundScene: React.FC = () => {
  const f = useCurrentFrame();
  return (
    <Scene>
      <Kicker n="6" text="What the agents found" />
      <Headline>Both agents found the cause in the last layers</Headline>
      <div style={{display: 'flex', gap: 14, marginTop: 40, alignItems: 'flex-end', height: 120}}>
        {Array.from({length: 20}).map((_, l) => {
          const hot = l >= 17;
          const t = hot ? ease(f, 40 + (l - 17) * 8, 15) : 0;
          return (
            <div key={l} style={{flex: 1, textAlign: 'center'}}>
              <div style={{height: 80 + (hot ? 30 * t : 0), borderRadius: 8,
                background: hot && t > 0.5 ? (l === 19 ? C.sealed : '#f2a3a2') : C.faint}} />
              <div style={{fontSize: 20, color: C.muted, marginTop: 6}}>{l}</div>
            </div>
          );
        })}
      </div>
      <FadeUp start={60}><div style={{fontSize: 24, color: C.muted, marginTop: 6}}>the 20 transformer layers of TimesFM 2.5</div></FadeUp>
      <div style={{display: 'flex', gap: 46, marginTop: 34}}>
        <Card start={100} title="Claude Sonnet 5.5: bold" color={C.sonnet} width="50%">
          Found 10 “gate” neurons in layer 19 that block irregular trends. Switching them off: 13 % worse.
          <br />
          Built a <b>2-neuron correction channel</b> (rank {M.sonnet.rank}), later fitted to practice data.
        </Card>
        <Card start={160} title="GPT-6 Astra: careful" color={C.astra} width="50%">
          Chose <b>35 neurons</b> in layers 17 to 19 from synthetic test series only (rank {M.astra.rank}).
          <br />
          Froze the edit, then confirmed it on held-back series, with control experiments.
        </Card>
      </div>
      <FadeUp start={250}>
        <div style={{fontSize: 34, marginTop: 34, textAlign: 'center'}}>
          Independently, both picked neurons <b>192</b> and <b>861</b> of layer 19.
        </div>
      </FadeUp>
    </Scene>
  );
};

// 8. Results -------------------------------------------------------------------------------------------
export const ResultScene: React.FC = () => {
  const keys: EditKey[] = ['sonnet', 'astra', 'lora', 'full'];
  const e = data.example;
  const h = e.history.slice(-8);
  const last = h[h.length - 1];
  const all = [...h, ...e.actual, ...Object.values(e.forecast).flat()];
  return (
    <Scene>
      <Kicker n="7" text="Results on the sealed test" />
      <Headline>Every method helps; fine-tuning helps most</Headline>
      <div style={{display: 'flex', gap: 40, marginTop: 30}}>
        <div style={{width: 1000}}>
          <FadeUp start={15}><div style={{fontSize: 26, color: C.muted, marginBottom: 20}}>
            Forecast error (CRPS) on {fmtInt(data.split.series)} test series, compared with the original model</div></FadeUp>
          {keys.map((k, i) => (
            <ReductionBar key={k} label={METHOD[k].short} value={E[k].dcrps} color={METHOD[k].color} start={30 + i * 25}
              scale={26} />
          ))}
          <FadeUp start={180}>
            <div style={{fontSize: 28, marginTop: 20, lineHeight: 1.45}}>
              On the never-seen series (same order): {keys.map((k) => pct(E[k].unseen)).join(', ')}.
            </div>
          </FadeUp>
        </div>
        <div style={{flex: 1}}>
          <FadeUp start={200}><div style={{fontSize: 26, color: C.muted}}>The same series as before</div></FadeUp>
          <LineChart w={640} h={560} nx={h.length + 6} yMin={Math.min(...all) * 0.95} yMax={Math.max(...all) * 1.03}
            divider={h.length} dividerStart={200} dividerLabel={false}
            lines={[
              {values: h, x0: 0, color: C.ink, start: 200, dur: 1, width: 5},
              {values: [last, ...e.actual], x0: h.length - 1, color: C.ink, start: 200, dur: 1, dashed: true, width: 5,
                label: 'real', labelDy: -14},
              ...(['original', 'astra', 'sonnet', 'lora'] as MethodKey[]).map((k, i) => ({
                values: [last, ...e.forecast[k]], x0: h.length - 1, color: METHOD[k].color, start: 215 + i * 18, dur: 25, width: 5,
                label: k === 'original' ? 'original' : k === 'astra' ? 'Astra' : k === 'sonnet' ? 'Sonnet' : 'LoRA',
                labelDy: k === 'sonnet' ? 20 : k === 'lora' ? 54 : 0,
              })),
            ]} />
        </div>
      </div>
    </Scene>
  );
};

// 9. Side effects --------------------------------------------------------------------------------------
const SHORTNAME: Record<string, string> = {
  m4_monthly: 'M4 month', m4_quarterly: 'M4 quarter', hospital: 'hospital', 'hierarchical_sales/W': 'sales',
  m4_hourly: 'M4 hour', m4_weekly: 'M4 week', covid_deaths: 'COVID', 'saugeenday/W': 'river (W)',
  'us_births/W': 'births (W)', 'saugeenday/M': 'river (M)', 'us_births/M': 'births (M)',
};
const DATASETS = ['m4_monthly', 'm4_quarterly', 'hospital', 'hierarchical_sales/W', 'm4_hourly', 'm4_weekly',
  'covid_deaths', 'saugeenday/W', 'us_births/W', 'saugeenday/M', 'us_births/M'];

export const SideScene: React.FC = () => {
  const f = useCurrentFrame();
  const keys: EditKey[] = ['sonnet', 'astra', 'lora', 'full'];
  return (
    <Scene>
      <Kicker n="8" text="Side effects" />
      <Headline>Did the edit break the model somewhere else?</Headline>
      <FadeUp start={20}>
        <div style={{fontSize: 30, color: C.muted, marginTop: 14}}>
          11 other datasets nobody tuned on (M4 Monthly, Quarterly, Weekly, Hourly, hospital, COVID, sales and more).
          Each circle is one dataset.
        </div>
      </FadeUp>
      <div style={{display: 'flex', marginTop: 30, marginLeft: 360, gap: 18, opacity: ease(f, 40, 12)}}>
        {DATASETS.map((d) => (
          <div key={d} style={{width: 58, fontSize: 17, color: C.muted, textAlign: 'center', lineHeight: 1.15}}>
            {SHORTNAME[d]}
          </div>
        ))}
      </div>
      <div style={{marginTop: 4}}>
        {keys.map((k, r) => {
          const flags = E[k].sideFlag;
          return (
            <div key={k} style={{display: 'flex', alignItems: 'center', height: 104, opacity: ease(f, 50 + r * 30, 12)}}>
              <div style={{width: 360, fontSize: 32, fontWeight: 700, color: METHOD[k].color}}>{METHOD[k].short}</div>
              <div style={{display: 'flex', gap: 18}}>
                {DATASETS.map((d, i) => {
                  const t = ease(f, 60 + r * 30 + i * 3, 10);
                  const fl = flags[d];
                  const fill = fl > 0 ? C.sealed : fl < 0 ? C.lora : C.faint;
                  return <div key={d} style={{width: 58, height: 58, borderRadius: 29, background: fill,
                    transform: `scale(${t})`, border: `2px solid ${fl === 0 ? C.line : fill}`}} />;
                })}
              </div>
              <div style={{marginLeft: 40, fontSize: 30, opacity: ease(f, 80 + r * 30, 12)}}>
                <b>{E[k].sideWorse}</b> worse{E[k].sideBetter > 0 ? <>, <b>{E[k].sideBetter}</b> better</> : null}
              </div>
            </div>
          );
        })}
      </div>
      <FadeUp start={200}>
        <div style={{display: 'flex', gap: 40, fontSize: 26, color: C.muted, marginTop: 14}}>
          <span><span style={{color: C.sealed, fontWeight: 700}}>●</span> clearly worse</span>
          <span><span style={{color: C.lora, fontWeight: 700}}>●</span> clearly better</span>
          <span><span style={{color: C.line, fontWeight: 700}}>●</span> no clear change</span>
          <span>(“clearly”: more than two standard errors)</span>
        </div>
      </FadeUp>
      <FadeUp start={250}>
        <div style={{fontSize: 34, marginTop: 30}}>
          Worst case, M4 Hourly: Sonnet's edit <b style={{color: C.sealed}}>{pct(M.sonnet.side.m4_hourly)}</b>, Astra's edit{' '}
          <b style={{color: C.lora}}>{pct(M.astra.side.m4_hourly)}</b>.
        </div>
      </FadeUp>
    </Scene>
  );
};

// 10. Conclusion ---------------------------------------------------------------------------------------
export const ConclusionScene: React.FC = () => (
  <Scene>
    <Kicker n="9" text="Conclusion" />
    <Headline>What we learned</Headline>
    <div style={{marginTop: 46}}>
      <Bullet start={30} color={C.sonnet} size={38}>
        <b>LLM agents can find why a forecasting model fails</b>, from its weights alone, and test it with knock-outs
        and controls.
      </Bullet>
      <Bullet start={100} color={C.astra} size={38}>
        Their edits are <b>tiny and explainable</b> (rank {M.astra.rank} to {M.sonnet.rank}, one to three layers) and hold on
        series they never saw.
      </Bullet>
      <Bullet start={170} color={C.lora} size={38}>
        But <b>fine-tuning is still more accurate</b>. The bold edit gained more and broke other data; the careful edit
        gained less and broke nothing.
      </Bullet>
      <Bullet start={240} color={C.muted} size={38}>
        Next: make agents keep a <b>preservation set</b> and an <b>untouched time window</b> as part of the task.
      </Bullet>
    </div>
  </Scene>
);

// 11. Credits ------------------------------------------------------------------------------------------
export const CreditsScene: React.FC = () => (
  <AbsoluteFill style={{backgroundColor: C.bg, fontFamily: FONT, alignItems: 'center', justifyContent: 'center', textAlign: 'center'}}>
    <FadeUp start={5}><div style={{fontSize: 96, fontWeight: 800}}>NeuralTrimmer</div></FadeUp>
    <FadeUp start={20}>
      <div style={{fontSize: 32, marginTop: 20, lineHeight: 1.5}}>
        Sina Mirshahi, Taha Falatouri, Patrick Brandtner, Mehran Nasseri, Zuzana Kominkova Oplatkova
      </div>
      <div style={{fontSize: 26, color: C.muted, marginTop: 10, lineHeight: 1.5}}>
        University of Applied Sciences Upper Austria · Josef Ressel Centre for Predictive Value Network Intelligence ·
        Tomas Bata University in Zlín
      </div>
    </FadeUp>
    <FadeUp start={40}>
      <div style={{fontSize: 34, marginTop: 44, color: C.sonnet, fontWeight: 600}}>github.com/FH-Prevail/NeuralTrimmer</div>
      <div style={{fontSize: 26, color: C.muted, marginTop: 10}}>Paper draft for IDA 2027</div>
    </FadeUp>
  </AbsoluteFill>
);

