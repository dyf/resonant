// A hi-hat's step: two cymbals face to face (plate_step.hpp), the air between them, and where they touch. The top one rides on a rod
// that the pedal moves, and is simulated in the rod's frame: its displacement is from the rod, it feels the rod's acceleration, and
// its gap to the bottom one is what it is at rest and the rod's place more. The bottom one's middle is held fast by the stand's cup.
#include "grid_kernels.hpp"
#include "plate_step.hpp"

namespace resonant {
namespace {

constexpr float HAND = 0.04f;                // s: how soon the hand stops the stick's ring: held firmly
constexpr float MM = 0.14f;                  // displacement a millimetre
constexpr float METRES = 1e-3f / MM;         // metres a unit of displacement
constexpr float MEET = 6 * MM;               // cells further apart at rest than this never touch

/** The rod: where it is from where the cymbals first meet, and how fast it moves and speeds up, a step. */
struct Rod { float place, speed, acceleration; };
/** At step s: it goes where the pedal sends it, critically damped. */
Rod rodAt(const HihatIn &in, unsigned s) {
  const float t = float(s) * in.dt, w = in.rodRate, a = in.rod - in.rodTo, b = in.rodSpeed + w * a;
  const float left = expo(-w * t), way = a + b * t;
  return {in.rodTo + way * left, left * (b - w * way) * in.dt, left * (w * w * way - 2.0f * w * b) * in.dt * in.dt};
}

// ---- the air ----
//
// The layer is thin and as wide as the cymbals, so its pressure is the same all the way across and the air moves along it. On the top
// cymbal's cells: the pressure in each (Pa over the room's), and the air's speed through the faces between them (m/s). Each step the
// pressure's slope drives the air, against its drag on the two walls (in a narrow gap it hardly moves); then what flows in and how
// fast the gap closes squeeze each cell's air. At the rim it goes out through a slit into the room, losing the speed it had (a jet).
// The pressure pushes the cymbals apart: their thud as they shut, the spring that keeps a loosely shut pair rattling. The air blown
// out at the rim is heard.

constexpr float VISCOSITY = 1.8e-5f;         // Pa s
constexpr float DENSITY = 1.2f;              // kg / m^3
constexpr float AIR_STIFF = 1.42e5f;         // Pa: the density times the speed of sound squared
constexpr float NARROWEST = 2e-5f;           // m: no gap is taken narrower
constexpr float VACUUM = -9e4f;              // Pa: nor the pressure lower

// What the walls take of the air: 12 viscosity / gap^2 of a slow flow. A sound shakes only a thin layer of it at each wall, which takes
// more the faster it goes back and forth, 1.5 sqrt(2 w viscosity / density) / gap a second (the heat it loses there with it). That is
// LAYER, and LAYER_FAST of how far the air is from a speed that follows its own LATE: within a third of it from 500 Hz to 16 kHz.
constexpr float LAYER = 0.35f, LAYER_FAST = 1.9f;   // m/s
constexpr float LATE = 25133.0f;                    // 1/s: 4 kHz

/** What of the air's laws stays the same through a batch. */
struct AirLaw {
  float inside, rim;                         // the speed a pascal across a face gives in a step: between cells, out through the slit
  float jet, drag, stiff;                    // what the slit and the walls take of the speed; what a step's squeezing adds
  float layer, fast, follows;                // what the layers at the walls take, the part of it that follows, how much it does in a step
  float cells, closing;                      // cells a metre; metres a second for a step's closing
  float widest;                              // how much wider than a cell's gap a face of it may be: more, and a step could not follow its air
  AirLaw(const HihatIn &in, float dt)
      : inside(dt / (DENSITY * in.ax)), rim(dt / (DENSITY * (0.5f * in.ax + in.al))), jet(0.5f * dt / (0.5f * in.ax + in.al)),
        drag(dt * (12.0f * VISCOSITY / DENSITY)), stiff(dt * AIR_STIFF), layer(dt * (LAYER + LAYER_FAST)), fast(dt * LAYER_FAST),
        follows(1.0f - expo(-LATE * in.dt)), cells(1.0f / in.ax), closing(METRES / in.dt),
        widest(0.45f * in.ax * in.ax * DENSITY / (AIR_STIFF * dt * dt)) {}
};

struct Face { float open, square, loses, gives, width; };
/** The face between a cell (here: 1 in the cymbal) and the next one: whether it is there (open), how much speed a pascal across it gives,
 * how wide it is. Of the air's speed the walls and the slit leave it square / loses in a step. INNER: both are known to be in it. */
template <bool INNER> [[gnu::always_inline]] inline Face faceOf(const AirLaw &air, float here, float beyond, float gap, float gapNext, float speed) {
  if constexpr (INNER) {
    const float width = least(0.5f * (gap + gapNext), air.widest * least(gap, gapNext)), square = width * width;
    return {1.0f, square, square + air.drag + air.layer * width, air.inside, width};
  }
  const float both = here * beyond;
  const float width = both > 0.0f ? least(0.5f * (gap + gapNext), air.widest * least(gap, gapNext)) : here > 0.0f ? gap : gapNext, square = width * width;
  return {most(here, beyond), square, square * (1.0f + (1.0f - both) * air.jet * size(speed)) + air.drag + air.layer * width,
          air.rim + both * (air.inside - air.rim), width};   // (a choice between the two would be looked up, a cell at a time)
}

/** How many steps the air takes to one of the cymbals'. Sound may cross only so much of a cell in each: 8 (c dt / cell)^2 is under 2 (at
 * 4 it would blow up). */
unsigned airSteps(const HihatIn &in) {
  const float crossed = in.dt * in.dt * (AIR_STIFF / DENSITY) / (in.ax * in.ax);
  unsigned n = 1;
  while (8.0f * crossed > 2.0f * float(n * n)) n++;
  return n;
}

/** A step of the cymbals' for the air, in STEPS of its own (2: or more, `steps`): S.press at the end of it is what pushes them.
 * sampleEnds: what leaves at the rim is wanted (S.blown). The later steps take the gaps and the drag as the first found them. */
template <unsigned STEPS>
void blow(HihatState &S, const Rod &rod, const float *u, const float *before, bool sampleEnds, unsigned steps, const Part &part) {
  const Cell G = S.G, H = G / 2, from = S.band[part.from(BANDS)], to = S.band[part.to(BANDS)];
  const HihatIn in = S.in;   // (copied, as in every phase: the cell loops need not read it again)
  const AirLaw air(in, in.dt / float(steps));
  // (a gap closed on air is a spring as stiff as the gap is narrow: at a longer step, none is taken so narrow that it would run away)
  const float place = rod.place, speed = rod.speed, narrowest = NARROWEST * (isCorrected(in) ? most(1.0f, in.dt * 96000.0f) : 1.0f);
  // two rows of gaps, this one's and the next one's: each is worked out once (and a vector more, for the last cell's face)
  alignas(64) float gaps[2][GRID_MOST];
  const auto measure = [&](Cell j) {
    float *gap = gaps[j % 2];
    const float *rest = S.gap + j * G, *top = u + j * G, *low = top + H;
    ALONG_ROW
    for (Cell i = 0; i < H + LANES; i++) gap[i] = most((rest[i] + place + (top[i] - low[i])) * METRES, narrowest);
  };
  // the air's speed through the right and lower faces of row j's cells: the first step's
  const auto driveSpan = [&](auto inner, Cell j, Span row) {
    constexpr bool INNER = decltype(inner)::value;
    const float *gap = gaps[j % 2], *under = gaps[(j + 1) % 2];
    ALONG_ROW
    for (Cell i = row.from; i < row.to; i++) {
      const Cell k = j * G + i;
      const float here = INNER ? 1.0f : S.mask[k], p = S.press[k];
      const Face right = faceOf<INNER>(air, here, INNER ? 1.0f : S.mask[k + 1], gap[i], gap[i + 1], S.right[k]);
      const Face down = faceOf<INNER>(air, here, INNER ? 1.0f : S.mask[k + G], gap[i], under[i], S.down[k]);
      // three quotients out of one division: they are what the air costs most
      const float over = 1.0f / (right.loses * down.loses * gap[i]);
      const float byRight = right.open * over * (down.loses * gap[i]), byDown = down.open * over * (right.loses * gap[i]);
      const float keepRight = byRight * right.square, keepDown = byDown * down.square;
      const float lagRight = byRight * right.width * air.fast * S.lateRight[k], lagDown = byDown * down.width * air.fast * S.lateDown[k];
      const float toRight = keepRight * S.right[k] + lagRight - keepRight * right.gives * (S.press[k + 1] - p);
      const float toDown = keepDown * S.down[k] + lagDown - keepDown * down.gives * (S.press[k + G] - p);
      S.right[k] = toRight;
      S.down[k] = toDown;
      S.flowRight[k] = toRight * right.width;
      S.flowDown[k] = toDown * down.width;
      S.spring[k] = air.stiff * over * (right.loses * down.loses);
      if constexpr (STEPS == 1) {
        S.lateRight[k] += air.follows * (toRight - S.lateRight[k]);
        S.lateDown[k] += air.follows * (toDown - S.lateDown[k]);
      } else {
        S.keepRight[k] = keepRight;
        S.keepDown[k] = keepDown;
        S.lagRight[k] = lagRight;
        S.lagDown[k] = lagDown;
        S.driveRight[k] = keepRight * right.gives;
        S.driveDown[k] = keepDown * down.gives;
        S.wideRight[k] = right.width;
        S.wideDown[k] = down.width;
      }
    }
  };
  const auto drive = [&](Cell j) {
    const Span row = wholeVectors(S.faceLo[j], S.faceHi[j], H);
    // whole vectors of cells with metal on either side of both faces: most of them, and they need nothing of the rim
    const Cell a = row.from + (most(Cell(S.innerLo[j]), row.from) - row.from + LANES - 1) / LANES * LANES;
    const Cell z = S.innerHi[j] > a ? a + (S.innerHi[j] - a) / LANES * LANES : a;
    if (z == a) return driveSpan(std::false_type(), j, row);
    driveSpan(std::false_type(), j, {row.from, a});
    driveSpan(std::true_type(), j, {a, z});
    driveSpan(std::false_type(), j, {z, row.to});
  };
  // a later step's
  const auto driveOn = [&](Cell j, bool last) {
    const Span row = wholeVectors(S.faceLo[j], S.faceHi[j], H);
    const float follows = last ? air.follows : 0.0f;
    ALONG_ROW
    for (Cell k = j * G + row.from; k < j * G + row.to; k++) {
      const float p = S.press[k];
      const float toRight = S.keepRight[k] * S.right[k] + S.lagRight[k] - S.driveRight[k] * (S.press[k + 1] - p);
      const float toDown = S.keepDown[k] * S.down[k] + S.lagDown[k] - S.driveDown[k] * (S.press[k + G] - p);
      S.right[k] = toRight;
      S.down[k] = toDown;
      S.flowRight[k] = toRight * S.wideRight[k];
      S.flowDown[k] = toDown * S.wideDown[k];
      S.lateRight[k] += follows * (toRight - S.lateRight[k]);
      S.lateDown[k] += follows * (toDown - S.lateDown[k]);
    }
  };
  // what flows in, and how fast the gap closes, squeeze the air in row j's cells
  const auto squeeze = [&](Cell j, bool first) {
    if (first)
      eachCellOf(S, 0, j, j + 1, CELL(Cell k) { S.shuts[k] = ((u[k] - before[k]) - (u[k + H] - before[k + H]) + speed) * air.closing; });
    eachCellOf(S, 0, j, j + 1, CELL(Cell k) {
      const float leaves = (S.flowRight[k] - S.flowRight[k - 1] + S.flowDown[k] - S.flowDown[k - G]) * air.cells;
      S.press[k] = S.mask[k] * most(S.press[k] - S.spring[k] * (leaves + S.shuts[k]), VACUUM);
    });
  };
  for (unsigned n = 0; n < steps; n++) {
    if (n > 0) part.wait();   // (the pressure in the next part's cells)
    if (n == 0 && from < to) measure(from);
    // a row is squeezed as soon as its faces are done: none of the later ones looks at it. But the first one's push on the part
    // before, and what comes from there, wait for each other
    for (Cell j = from; j < to; j++) {
      if (n == 0) { measure(j + 1); drive(j); }
      else driveOn(j, n + 1 == steps);
      if (j > from) squeeze(j, n == 0);
    }
    part.wait();
    if (from < to) squeeze(from, n == 0);
  }
  if (!sampleEnds) return;
  // (through the faces that have no cell beyond: only cells at the rim have any)
  for (Cell n = S.rimBand[part.from(BANDS)]; n < S.rimBand[part.to(BANDS)]; n++) {
    const Cell k = S.rims[n];
    S.blown[k] = in.ab * ((1.0f - S.mask[k + 1]) * S.flowRight[k] - (1.0f - S.mask[k - 1]) * S.flowRight[k - 1] +
                                      (1.0f - S.mask[k + G]) * S.flowDown[k] - (1.0f - S.mask[k - G]) * S.flowDown[k - G]);
  }
}

// ---- touching ----

/**
 * The force between two cells that would overlap by d0 after the step if they did not feel each other, and overlap by d now. They
 * push by hard x^1.5 + sticky (x - d), x the overlap the push leaves them with, `moves` apart for each unit of it: x solves
 * x - d0 + moves push(x) = 0. The left side grows with x and curves up, so Newton's steps from d0 come down on it without
 * overshooting; four land within 1e-4 of the force, always a touch under it.
 */
[[gnu::always_inline]] inline float touchForce(float d0, float d, float moves, float hard, float sticky) {
  d0 = most(d0, 0.0f);
  float x = d0;
  for (int n = 0; n < 4; n++) {
    const float root = __builtin_sqrtf(x), push = hard * x * root + sticky * (x - d), on = push > 0.0f ? moves : 0.0f;
    x = most(x - (x - d0 + on * push) / (1.0f + on * (hard * (1.5f * root) + sticky)), 0.0f);
  }
  // (the push grows with the overlap: if the whole overlap does not push, nothing does)
  return hard * d0 * __builtin_sqrtf(d0) + sticky * (d0 - d) > 0.0f ? most((d0 - x) / moves, 0.0f) : 0.0f;
}

/** The facing cells of this part's bands that meet in the step, pressed apart and rubbed. A pair is in one row, just swept. */
void touch(HihatState &S, float rod, const float *u, float *next, const Part &part) {
  const Cell H = S.G / 2;
  const HihatIn in = S.in;
  const float yields = 1.0f / (1.0f + in.s0);   // how far a push moves a cell (its finger's damping left out)
  for (unsigned band = part.from(BANDS); band < part.to(BANDS); band++) {
    float top = 0, low = 0, over = 0;   // (how far the cells overlap, all together: 0, none do)
    eachCellOf(S, 0, S.band[band], S.band[band + 1], CELL(Cell k) { over += most(0.0f, next[k + H] - next[k] - (S.gap[k] + rod)); });
    // a lot at a time, gathered into short arrays, so that the solve runs in whole vectors; then put back
    constexpr Cell LOT = 64;
    for (Cell n = S.pairBand[band]; over > 0 && n < S.pairBand[band + 1]; n += LOT) {
      const Cell m = least(LOT, S.pairBand[band + 1] - n), whole = (m + LANES - 1) / LANES * LANES;
      const std::uint32_t *pair = S.pairs + n;
      alignas(64) float gap[LOT], a[LOT], b[LOT], aNow[LOT], bNow[LOT], aPull[LOT], bPull[LOT];
      float overlaps = 0;
      for (Cell q = 0; q < m; q++) {
        const Cell k = pair[q];
        gap[q] = S.gap[k] + rod;
        a[q] = next[k]; b[q] = next[k + H];
        aNow[q] = u[k]; bNow[q] = u[k + H];
        aPull[q] = S.pull[k]; bPull[q] = S.pull[k + H];
      }
      for (Cell q = m; q < whole; q++) { gap[q] = 1e9f; a[q] = b[q] = aNow[q] = bNow[q] = aPull[q] = bPull[q] = 0; }   // (never meet)
      ALONG_ROW
      for (Cell q = 0; q < whole; q++) overlaps += most(0.0f, b[q] - a[q] - gap[q]);
      if (!(overlaps > 0)) continue;
      ALONG_ROW
      for (Cell q = 0; q < whole; q++) {
        const float overlap = -(gap[q] + a[q] - b[q]), overlapNow = -(gap[q] + aNow[q] - bNow[q]);
        const float force = touchForce(overlap, overlapNow, 2.0f * yields, in.ck, in.cv), rub = force > 0 ? in.cf : 0.0f;
        const float aFree = a[q] + yields * force, bFree = b[q] - yields * force;
        const float aTo = aFree - rub * (aFree - aNow[q]), bTo = bFree - rub * (bFree - bNow[q]);
        top += aPull[q] * (aTo - a[q]);
        low += bPull[q] * (bTo - b[q]);
        a[q] = aTo;
        b[q] = bTo;
      }
      for (Cell q = 0; q < m; q++) { next[pair[q]] = a[q]; next[pair[q] + H] = b[q]; }
    }
    S.sums[band].touch[0] = top;
    S.sums[band].touch[1] = low;
  }
}

// ---- the cymbals ----

template <Touch TOUCH>
void sweep(HihatState &S, Corrected &bends, const Pushes &pushes, float mu2, const Rod &rod, const float *u, float *next, const Part &part) {
  const HihatIn in = S.in;
  const Cell H = S.G / 2;
  const float press = pushes.finger, acceleration = rod.acceleration;
  // pressed together, the pair stops sooner: not until the rod is down to where the rims meet, fully from half a millimetre below
  const float pressed = in.sc * least(1.0f, most(0.0f, -rod.place / (0.5f * MM)));
  sweepCells(S, bends, u, next, part.from(BANDS), part.to(BANDS), CELL(auto plate, Cell i, Cell j, Cell k, const Bent &bent, float &give) {
    const float c = u[k], finger = TOUCH == Touch::none ? 0.0f : S.finger[k];
    const float loss = in.s0 + in.fdamp * finger + pressed, yields = 1.0f / (1.0f + loss), moved = c - next[k];
    float moves = (1.0f - loss) * moved + metal(S, in, mu2, u, k, bent);
    float pushed = (plate == 0 ? in.af * S.press[k] : -in.af * S.press[k - H]) - press * finger;
    if constexpr (TOUCH == Touch::hits) pushed -= struckBy(in, pushes, i, j);
    if constexpr (plate == 0) {   // the top one's middle is on the clutch's felts, which spring back at once and, some of it, a little late
      const float held = S.clamp[k];
      S.fe[k] = in.fr * (S.fe[k] + in.fk * held * moved);
      moves -= in.rk * held * c + S.fe[k];
      pushed -= acceleration;
    }
    const bool cup = plate == 1 && S.clamp[k] > 0.5f;   // the bottom one's is held fast
    give = cup ? 0.0f : yields;
    return cup ? 0.0f : c + moves * yields + pushed;
  });
}

/** What the microphone hears of the pair, on the grid one cymbal would have to itself (H x H): the speed of their mean and its
 * blocks', half the speed they part at, the air blown out at the rim. */
void speeds(HihatState &S, float rod, const float *u, const float *before, float perSample, const Part &part) {
  const Cell G = S.G, H = G / 2, HH = H * H, from = part.from(H / 2), to = part.to(H / 2);
  for (Cell j = 2 * from; j < 2 * to; j++) {
    const Cell row = (j + H / 2) * G;
    float *mean = S.speed + j * H, *half = mean + HH * 5 / 4, *rim = half + HH;
    ALONG_ROW
    for (Cell i = 0; i < H; i++) {
      const Cell k = row + i;
      const float top = u[k] - before[k] + rod * S.mask[k], low = u[k + H] - before[k + H];
      mean[i] = 0.5f * (top + low) * perSample;
      half[i] = 0.5f * (top - low) * perSample;
      rim[i] = S.blown[k] * perSample;
    }
  }
  blockSpeeds(S.speed, H, from, to);
}

}  // namespace

void hihatReset(HihatState &S) {
  restPlates(S);
  reaches(S);
  const Cell G = S.G, H = G / 2;
  for (Cell i = 0; i < G * G; i++) S.fe[i] = S.press[i] = S.right[i] = S.down[i] = S.flowRight[i] = S.flowDown[i] = S.shuts[i] = S.blown[i] = S.spring[i] = S.lateRight[i] = S.lateDown[i] = 0;
  for (Cell i = 0; i < G * G; i++) S.keepRight[i] = S.keepDown[i] = S.lagRight[i] = S.lagDown[i] = S.driveRight[i] = S.driveDown[i] = 0, S.wideRight[i] = S.wideDown[i] = 1;
  for (Cell j = 0; j < G; j++) {   // a face belongs to the cell on its left, or above it
    std::uint32_t lo = std::uint32_t(G), hi = 0;
    for (Cell r = j; r < least(j + 2, G); r++)
      if (S.hi[r] > S.lo[r]) {
        lo = least(lo, S.lo[r]);
        hi = most(hi, std::uint32_t(S.hi[r] - H));
      }
    S.faceLo[j] = hi ? lo - 1 : 0;
    S.faceHi[j] = hi;
    // the longest run of cells with both faces inside
    const auto inner = [&](Cell i) { return j + 1 < G && i + 1 < H && S.mask[j * G + i] * S.mask[j * G + i + 1] * S.mask[(j + 1) * G + i] != 0; };
    S.innerLo[j] = S.innerHi[j] = 0;
    for (Cell i = 0; i < H; i++) {
      Cell e = i;
      while (inner(e)) e++;
      if (e - i > S.innerHi[j] - S.innerLo[j]) { S.innerLo[j] = std::uint32_t(i); S.innerHi[j] = std::uint32_t(e); }
      i = e;
    }
  }
  std::uint32_t n = 0;
  for (unsigned b = 0; b < BANDS; b++) {
    S.rimBand[b] = n;
    for (Cell k = S.band[b] * G; k < S.band[b + 1] * G; k++)
      if (k % G < H && S.mask[k] != 0 && S.mask[k + 1] * S.mask[k - 1] * S.mask[k + G] * S.mask[k - G] == 0) S.rims[n++] = std::uint32_t(k);
  }
  S.rimBand[BANDS] = n;
  n = 0;
  for (unsigned b = 0; b < BANDS; b++) {
    S.pairBand[b] = n;
    for (Cell j = S.band[b]; j < S.band[b + 1]; j++)
      for (Cell k = j * G + S.lo[j]; k < j * G + S.hi[j]; k++)
        if (S.gap[k] < MEET && S.mask[k] != 0 && S.mask[k + H] != 0) S.pairs[n++] = std::uint32_t(k);
  }
  S.pairBand[BANDS] = n;
}
void hihatRestretch(HihatState &S) { restretch(S); }

unsigned hihatRun(HihatState &S, const Part &part) {
  const HihatIn in = S.in;
  const Cell G = S.G, NN = G * G, H = G / 2, from = S.band[part.from(BANDS)], to = S.band[part.to(BANDS)];
  const Strokes strokes(S, in, HAND);
  const Delays delays = shareOf(S.earStart, part), pairDelays = shareOf(S.earPair, part);
  const unsigned windSteps = airSteps(in);
  const unsigned curved = curveEvery(in);
  const bool finger = fingerTouches(in), stretches = in.vk > 0;
  if (finger) placeFinger(S, in, from, to);
  if (stretches && S.stretch[0].strength != in.vk) {
    part.wait();
    if (part.first()) restretch(S);
    part.wait();
  }
  correctAgain(S, part);
  // every part follows these alike; the first keeps them for the next batch
  StretchState stretch[2] = {S.stretch[0], S.stretch[1]};
  Sticks sticks = S.sticks[0];
  Smooth smooth;
  Corrected bends;   // (its rows, clear at first: what lies beside a cymbal's cells is read too, and must be a number)
  for (unsigned i = 0; i <= SHELL_PLACES; i++) smooth.were[i] = S.shapesWere[i];
  const unsigned at = unsigned(sticks.at);
  unsigned now = S.now, made = 0;

  for (unsigned s = 0; s < in.steps; s++) {
    const float *u = S.moved + now * NN;
    float *next = S.moved + (1 - now) * NN;   // (a step ago, until the sweep)
    const bool sampleEnds = s % in.K == in.K - 1;
    const Rod rod = rodAt(in, s);
    Pushes pushes;
    strokes.step(in, u, next, G, s, sticks, pushes);   // (it may look at `next`: blow waits for every part before the sweep)
    if (finger) pushes.finger = fingerForce(in, s);
    if (stretches) stretchPull(S, u, s, stretch, part);
    if (s % in.K == 0) {   // a sample
      if (in.sh > 0 && (at + made) % curved == 0) followCurve(S, u, float(in.K * curved), 0.0f, smooth, part);
      speeds(S, rod.speed, u, next, 1.0f / (HEARD_RATE * in.dt), part);
      part.wait();
      sendOff(S, S.earStart, delays, S.onWay, at + made);
      sendOff(S, S.earPair, pairDelays, S.lowOnWay, at + made);
      part.wait();
      if (part.first()) S.tape[made] = hear(S, in, H, (at + made) % EAR_RING, sticks);
    }
    if (windSteps == 1) blow<1>(S, rod, u, next, sampleEnds, 1, part);
    else blow<2>(S, rod, u, next, sampleEnds, windSteps, part);
    const float mu2 = in.mu2 + in.mu2_step * float(s);
    if (pushes.struck) sweep<Touch::hits>(S, bends, pushes, mu2, rod, u, next, part);
    else if (finger) sweep<Touch::finger>(S, bends, pushes, mu2, rod, u, next, part);
    else sweep<Touch::none>(S, bends, pushes, mu2, rod, u, next, part);
    touch(S, rod.place, u, next, part);
    part.wait();
    if (stretches) stretchStep(S, next, stretch, part);
    if (s % GLOW_STEPS == GLOW_STEPS - 1) glowOn(S, next, in.glowKept, from, to);
    if (sampleEnds) made++;
    now = 1 - now;
    part.wait();   // the next step reads its neighbours' cells
  }

  letGo(S.moved, 2 * NN, part, 1e-25f);
  letGo(S.press, NN, part, 1e-20f);
  letGo(S.right, NN, part, 1e-20f);
  letGo(S.down, NN, part, 1e-20f);
  if (part.first()) {
    if (stretches && in.steps > 0) addSquares(S, in.steps - 1, stretch);
    S.now = now;
    S.stretch[0] = stretch[0];
    S.stretch[1] = stretch[1];
    S.sticks[0] = sticks;
    for (unsigned i = 0; i <= SHELL_PLACES; i++) S.shapesWere[i] = smooth.were[i];
  }
  return made;
}

}  // namespace resonant
