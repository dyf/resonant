/** The songs the page comes with, the ones in examples/: in the notation (docs/notation.md), or scores (docs/headless.md). */
import funk from '../../examples/funk.txt';
import rock from '../../examples/song.txt';
import piano from '../../examples/piano.txt';
import groove from '../../examples/groove.json';

export const SONGS = { funk: { name: 'Funk', score: funk }, rock: { name: 'Rock', score: rock }, piano: { name: 'Piano', score: piano }, groove: { name: 'Short groove', score: groove } };
