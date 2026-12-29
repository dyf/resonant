// The stick's numbers (runtime/src/plate_step.hpp has what they are), and where plate.wgsl keeps its words. Once a program.

const STICK_SHAPES = 11u;
const STICK_HZ = array<f32, 11>(364.3, 943.7, 1705.0, 2653.0, 3895.8, 5423.1, 7178.5, 9173.4, 11453.2, 14008.0, 16800.4);
const STICK_TIP = array<f32, 11>(8.337, 14.066, 20.994, 19.834, 15.432, 13.896, 13.584, 12.577, 11.428, 11.041, 11.043);
const STICK_CONTACT = 0.02;   // s after landing that it may touch
// four sticks' words: place, speed, eleven bends, their eleven speeds; then what they left, the microphone's six, and `known`
const BEND = 2u;
const SWING = 13u;
const LEFT = 96u;
const RING_ROW = 107u;
const KNOWN = 113u;
const STICK_WORDS = 114u;
