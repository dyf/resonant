// Adding up over all the threads, where the device can add over a subgroup at once. (sums_plain.wgsl: where it cannot.)

/** Each of v's numbers, added up over the threads. */
fn $sumAll(id: Thread, v: ptr<function, array<f32, $SUMS>>) {
  let groups = $WG / id.sgs; let group = id.li / id.sgs;
  for (var a = 0u; a < $SUMS; a++) {
    let part = subgroupAdd((*v)[a]);
    if (id.sgi == 0u) { W[$sum + a * $GROUPS + group] = part; }
  }
  workgroupBarrier();
  for (var a = 0u; a < $SUMS; a++) {
    var part = 0.0;
    for (var g = id.sgi; g < groups; g += id.sgs) { part += W[$sum + a * $GROUPS + g]; }
    (*v)[a] = subgroupAdd(part);
  }
}

/** Power n's shapes over all the cells: this subgroup's part. */
fn $shapeSum(id: Thread, n: u32, v: $Pair) {
  let part = subgroupAdd(v);
  if (id.sgi != 0u) { return; }
  let group = id.li / id.sgs;
  for (var plate = 0u; plate < $PLATES; plate++) {
    W[$shapeSums + (plate * 21u + max(2u * n, 1u) - 1u) * $GROUPS + group] = part[2u * plate];
    if (n > 0u) { W[$shapeSums + (plate * 21u + 2u * n) * $GROUPS + group] = part[2u * plate + 1u]; }
  }
}
/** Then the subgroups' parts of each, a thread each, into W[$shape + li]. */
fn $shapeTotals(id: Thread) {
  workgroupBarrier();
  if (id.li >= $PLATES * 21u) { return; }
  var all = 0.0;
  for (var g = 0u; g < $WG / id.sgs; g++) { all += W[$shapeSums + id.li * $GROUPS + g]; }
  W[$shape + id.li] = all;
}
