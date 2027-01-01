/** The songs the page comes with, the ones in examples/: in the notation (docs/notation.md), or scores (docs/headless.md). */
import funk from '../../examples/funk.txt';
import rock from '../../examples/song.txt';
import piano from '../../examples/piano.txt';
import groove from '../../examples/groove.json';
import bach from '../../examples/songs/bach-prelude.txt';
import satie from '../../examples/songs/satie-gymnopedie.txt';
import joplin from '../../examples/songs/joplin-maple-leaf.txt';
import morton from '../../examples/songs/morton-jelly-roll.txt';
import frankie from '../../examples/songs/frankie-and-johnny.txt';
import joy from '../../examples/songs/soldiers-joy.txt';
import jig from '../../examples/songs/irish-washerwoman.txt';
import swing from '../../examples/songs/swing-low.txt';
import choclo from '../../examples/songs/villoldo-el-choclo.txt';
import sousa from '../../examples/songs/sousa-stars-and-stripes.txt';

export const SONGS = {
  funk: { name: 'Funk', score: funk }, rock: { name: 'Rock', score: rock }, piano: { name: 'Piano', score: piano }, groove: { name: 'Short groove', score: groove },
  bach: { name: 'Prelude in C (Bach)', score: bach },
  satie: { name: 'Gymnopédie No. 1 (Satie)', score: satie },
  joplin: { name: 'Maple Leaf Rag (Joplin)', score: joplin },
  morton: { name: 'Jelly Roll Blues (Morton)', score: morton },
  frankie: { name: 'Frankie and Johnny', score: frankie },
  joy: { name: "Soldier's Joy", score: joy },
  jig: { name: 'The Irish Washerwoman', score: jig },
  swing: { name: 'Swing Low, Sweet Chariot', score: swing },
  choclo: { name: 'El Choclo (Villoldo)', score: choclo },
  sousa: { name: 'The Stars and Stripes Forever (Sousa)', score: sousa },
};
