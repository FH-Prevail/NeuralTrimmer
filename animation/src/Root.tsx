import React from 'react';
import {Composition} from 'remotion';
import {FPS, NeuralTrimmerVideo, TOTAL} from './Video';

export const RemotionRoot: React.FC = () => (
  <Composition id="NeuralTrimmer" component={NeuralTrimmerVideo} durationInFrames={TOTAL} fps={FPS} width={1920}
    height={1080} />
);
