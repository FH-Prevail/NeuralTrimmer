import React from 'react';
import {linearTiming, TransitionSeries} from '@remotion/transitions';
import {fade} from '@remotion/transitions/fade';
import {
  ChoiceScene, ConclusionScene, CreditsScene, FailureScene, FoundScene, IdeaScene, ResultScene, SideScene,
  SplitScene, TestScene, TitleScene,
} from './scenes';

// [scene, frames at 30 fps]
export const SCENES: [React.FC, number][] = [
  [TitleScene, 150],
  [IdeaScene, 450],
  [ChoiceScene, 360],
  [SplitScene, 360],
  [FailureScene, 420],
  [TestScene, 450],
  [FoundScene, 420],
  [ResultScene, 420],
  [SideScene, 420],
  [ConclusionScene, 420],
  [CreditsScene, 180],
];
export const FADE = 15;
export const TOTAL = SCENES.reduce((s, [, d]) => s + d, 0) - FADE * (SCENES.length - 1);

export const NeuralTrimmerVideo: React.FC = () => (
  <TransitionSeries>
    {SCENES.map(([Comp, d], i) => (
      <React.Fragment key={i}>
        {i > 0 && <TransitionSeries.Transition presentation={fade()} timing={linearTiming({durationInFrames: FADE})} />}
        <TransitionSeries.Sequence durationInFrames={d}>
          <Comp />
        </TransitionSeries.Sequence>
      </React.Fragment>
    ))}
  </TransitionSeries>
);
