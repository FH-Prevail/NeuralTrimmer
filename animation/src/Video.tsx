import React from 'react';
import {Audio, Sequence, staticFile} from 'remotion';
import {linearTiming, TransitionSeries} from '@remotion/transitions';
import {fade} from '@remotion/transitions/fade';
import {SceneScale} from './components';
import {
  ChoiceScene, ConclusionScene, CreditsScene, FailureScene, FoundScene, IdeaScene, ResultScene, SideScene,
  SplitScene, TestScene, TitleScene,
} from './scenes';
import voice from './voice.json';

export const FPS = 30;
export const FADE = 15;
const LEAD = 12; // narration starts this many frames into a scene
const TAIL = 30; // quiet frames after the narration, before the next scene fades in

// [voice clip, scene, designed length in frames]
const BASE: [keyof typeof voice, React.FC, number][] = [
  ['s01', TitleScene, 150],
  ['s02', IdeaScene, 450],
  ['s03', ChoiceScene, 360],
  ['s04', SplitScene, 360],
  ['s05', FailureScene, 420],
  ['s06', TestScene, 450],
  ['s07', FoundScene, 420],
  ['s08', ResultScene, 420],
  ['s09', SideScene, 420],
  ['s10', ConclusionScene, 420],
  ['s11', CreditsScene, 180],
];

// Each scene lasts at least as long as its narration plus lead and tail.
export const SCENES = BASE.map(([clip, Comp, base]) => {
  const frames = Math.max(base, Math.ceil(voice[clip] * FPS) + LEAD + TAIL);
  return {clip, Comp, frames, scale: base / frames};
});
export const TOTAL = SCENES.reduce((s, x) => s + x.frames, 0) - FADE * (SCENES.length - 1);

export const NeuralTrimmerVideo: React.FC = () => (
  <TransitionSeries>
    {SCENES.map(({clip, Comp, frames, scale}, i) => (
      <React.Fragment key={clip}>
        {i > 0 && <TransitionSeries.Transition presentation={fade()} timing={linearTiming({durationInFrames: FADE})} />}
        <TransitionSeries.Sequence durationInFrames={frames}>
          <SceneScale.Provider value={scale}>
            <Comp />
          </SceneScale.Provider>
          <Sequence from={LEAD}>
            <Audio src={staticFile(`voice/${clip}.wav`)} />
          </Sequence>
        </TransitionSeries.Sequence>
      </React.Fragment>
    ))}
  </TransitionSeries>
);
