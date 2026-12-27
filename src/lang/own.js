/**
 * An instrument's physical values (spec.physics), which its controls and geometry read by name: what its fit to
 * recordings found, and what a piece's `physics` setting may give in their place (docs/fitting.md).
 *
 * spec.physics = [{ id, unit, min, max, about, value }]
 *   value: a list, one for each option of the instrument's `shape` control, in its order (the crash's, the ride's)
 *   min, max: what the engine takes, far wider than real instruments
 *
 * In the bodies (src/lang/control.js, src/lang/geometry.js) value `stiff` is own_stiff.
 */

export const ownNames = (spec) => (spec.physics ?? []).map((p) => `own_${p.id}`);

/** Which of each value's list these settings' shape has. */
function shapeAt(spec, ui) {
  if (typeof ui?.shape === 'number') return ui.shape;
  return Math.max(0, (spec.controls?.find((c) => c.id === 'shape')?.options ?? []).findIndex(([w]) => w === ui?.shape));
}

/** The values with these settings, in order: ui['physics.stiff'], else the shape's own. */
export function ownValues(spec, ui = {}) {
  if (!spec.physics) return [];
  const at = Math.floor(shapeAt(spec, ui) + 0.5);
  return spec.physics.map((p) => ui?.[`physics.${p.id}`] ?? p.value[Math.min(Math.max(at, 0), p.value.length - 1)]);
}

/** A list of physical values from [id, unit, min, max, about] rows and what each shape has. */
export const physicsOf = (rows, ...shapes) => rows.map(([id, unit, min, max, about]) => {
  const value = shapes.map((s) => s[id]);
  for (const v of value) if (!(v >= min && v <= max)) throw new Error(`physics ${id}: ${v} is not within ${min} to ${max}`);
  return { id, unit, min, max, about, value };
});
