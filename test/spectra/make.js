import { writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { SCENES, fingerprint } from './render.js';

const here = dirname(fileURLToPath(import.meta.url));
const out = {};
for (const [name, render] of Object.entries(SCENES)) { out[name] = fingerprint(render()); console.log(name, out[name].peak, out[name].peaks.map((p) => p.hz).join(' ')); }
writeFileSync(join(here, 'golden.json'), JSON.stringify(out, null, 0).replace(/\],/g, '],\n') + '\n');
