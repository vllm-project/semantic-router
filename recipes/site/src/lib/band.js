// The band: a session drawn as one ribbon of light through its models' lanes. Every turn holds its
// lane for a column and glides to the next one's. Pure geometry, so the static HTML and the client
// draw the same thing.

const f = (n) => Number(n.toFixed(1));

// lanes: each turn's lane, 0 on top. g.axis "x" runs left to right (lanes are heights), "y" runs
// down (lanes are places across). start and end: where the ribbon comes in and goes out.
export function bandCenter(lanes, g) {
  const across = (i) => g.first + i * g.pitch;
  const pts = [{ at: g.start, to: across(lanes[0]) }];
  for (let i = 0; i < lanes.length - 1; i += 1) {
    const step = Math.abs(lanes[i + 1] - lanes[i]);
    if (!step) continue;
    const mid = g.origin + g.column * (i + 1);
    const half = Math.min(g.glide + g.glideMore * step, g.column * 0.92) / 2;
    pts.push({ at: mid - half, to: across(lanes[i]) }, { at: mid + half, to: across(lanes[i + 1]), glide: true });
  }
  pts.push({ at: g.end, to: across(lanes.at(-1)) });
  return pts;
}

// The line at a distance from the ribbon's middle.
export function bandLine(pts, g, offset = 0) {
  const p = (at, to) => (g.axis === "y" ? `${f(to + offset)},${f(at)}` : `${f(at)},${f(to + offset)}`);
  return pts.map((q, i) => {
    if (!i) return `M${p(q.at, q.to)}`;
    if (!q.glide) return `L${p(q.at, q.to)}`;
    const before = pts[i - 1];
    const mid = before.at + (q.at - before.at) * 0.5;
    return `C${p(mid, before.to)} ${p(mid, q.to)} ${p(q.at, q.to)}`;
  }).join("");
}

// The ribbon itself, closed: its one edge there, its other edge back.
export function bandBody(pts, g) {
  const edge = bandLine(pts, g, -g.thick / 2);
  const back = [...pts].reverse().map((q, i, all) => ({ ...q, glide: i > 0 && !!all[i - 1].glide }));
  return `${edge}L${bandLine(back, g, g.thick / 2).slice(1)}Z`;
}

// Where its color changes: each lane's own on the flat, folded into shadow on the way between two.
export function bandStops(lanes, g) {
  const pts = bandCenter(lanes, g);
  const span = g.end - g.start;
  const at = (x) => Number(((x - g.start) / span).toFixed(4));
  const stops = [{ at: 0, lane: lanes[0] }];
  let turn = 0;
  pts.forEach((q, i) => {
    if (!q.glide) return;
    while (lanes[turn + 1] === lanes[turn]) turn += 1;
    const before = pts[i - 1];
    stops.push({ at: at(before.at), lane: lanes[turn] }, { at: at((before.at + q.at) / 2), lane: null }, { at: at(q.at), lane: lanes[turn + 1] });
    turn += 1;
  });
  stops.push({ at: 1, lane: lanes.at(-1) });
  return stops;
}
