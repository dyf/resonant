import { drum } from './drum.js';
import { cymbal } from './cymbal.js';
import { hihat } from './hihat.js';

/** All grid instruments, by id. Add a new one here; both backends and the tests pick it up. */
export const INSTRUMENTS = { drum, cymbal, hihat };
