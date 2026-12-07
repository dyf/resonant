import { drum } from './drum.js';
import { cymbal } from './cymbal.js';
import { hihat } from './hihat.js';
import { snare } from './snare.js';

/** All instruments, by id. Add a new one here; both backends and the tests pick it up. */
export const INSTRUMENTS = { drum, cymbal, hihat, snare };
