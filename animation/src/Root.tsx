import React from 'react';
import {Composition} from 'remotion';
import {NeuralTrimmerVideo, TOTAL} from './Video';

export const RemotionRoot: React.FC = () => (
  <Composition id="NeuralTrimmer" component={NeuralTrimmerVideo} durationInFrames={TOTAL} fps={30} width={1920}
    height={1080} />
);
