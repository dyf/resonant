// Adding up over all the threads by the workgroup's memory alone: 32 threads add an equal share each, then every one adds those 32.
// (sums_subgroups.wgsl: where the device can add over a subgroup at once.)

fn $sumOne(id: Thread, v: f32) -> f32 {
  let share = $WG / 32u;
  W[$sum + id.li] = v;
  workgroupBarrier();
  if (id.li < 32u) {
    var part = 0.0;
    for (var i = 0u; i < share; i++) { part += W[$sum + id.li * share + i]; }
    W[$sum + id.li * share] = part;
  }
  workgroupBarrier();
  var all = 0.0;
  for (var g = 0u; g < 32u; g++) { all += W[$sum + g * share]; }
  workgroupBarrier();
  return all;
}

/** Each of v's numbers, added up over the threads. */
fn $sumAll(id: Thread, v: ptr<function, array<f32, $SUMS>>) {
  for (var a = 0u; a < $SUMS; a++) { (*v)[a] = $sumOne(id, (*v)[a]); }
}

/** Power n's shapes over all the cells, into W[$shape + ...]. */
fn $shapeSum(id: Thread, n: u32, v: $Pair) {
  for (var plate = 0u; plate < $PLATES; plate++) {
    let re = $sumOne(id, v[2u * plate]); let im = $sumOne(id, v[2u * plate + 1u]);
    if (id.li == 0u) {
      W[$shape + plate * 21u + max(2u * n, 1u) - 1u] = re;
      if (n > 0u) { W[$shape + plate * 21u + 2u * n] = im; }
    }
  }
}
fn $shapeTotals(id: Thread) {}
