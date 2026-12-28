import { Plug } from "lucide-react";
import { Logo } from "@/components/Logo";
import { logoSrc } from "@/lib/logos";

// Router mode and Engine mode side by side, in one loop: an agent's turns reach the Router, where
// System One reads each and memory remembers the session, and each goes to a model among the
// levels; an app or gateway asks a decision model and gets answers back. SVG and CSS only
// (globals.css, `.ma`): the boxes have fixed geometry, so nothing moves the page, and with reduced
// motion it holds the first frame. Two geometries: wide, and narrow for phones.

// valueX: where an answer's value starts in its row, past the widest kind ("YES/NO").
const WIDE = {
  w: 560, h: 232, x: [16, 180, 350], cw: [124, 124, 194], font: 11, small: 9.5, rowH: 18, valueX: 58, models: true, asker: "App or gateway",
};
const NARROW = {
  w: 340, h: 232, x: [8, 118, 232], cw: [100, 102, 100], font: 10, small: 8.5, rowH: 18, valueX: 52, models: false, asker: "App/gateway",
};

function Lanes({ g, mode, levels, turns, engine }) {
  const [ax, bx, cx] = g.x;
  const [aw, bw, cw] = g.cw;
  const rowY = (i, top) => top + i * (g.rowH + 4);
  const levelTop = 24;
  const levelIndex = Object.fromEntries(levels.map((l, i) => [l.id, i]));
  const outTop = 144;
  const curve = (x0, y0, x1, y1) => `M${x0},${y0} C${(x0 + x1) / 2},${y0} ${(x0 + x1) / 2},${y1} ${x1},${y1}`;
  const routerMid = 61;
  const engineMid = 175;
  return (
    <svg viewBox={`0 0 ${g.w} ${g.h}`} className="ma-svg w-full h-auto" aria-hidden>
      {/* Router mode */}
      <g className={`ma-lane ${mode === "router" ? "ma-active" : ""}`}>
        <text x={ax} y={18} className="ma-caption">Router mode</text>
        <g>
          {turns.map((t, i) => (
            <g key={t.text} className="ma-chip" style={{ "--i": i }} data-i={i}>
              <rect x={ax} y={48} width={aw} height={26} rx={13} className="ma-chip-box" />
              <text x={ax + 12} y={65} className="ma-chip-text" style={{ fontSize: g.font }}>{g.models ? t.text : t.short || t.text}</text>
            </g>
          ))}
          <text x={ax} y={92} className="ma-muted" style={{ fontSize: g.small }}>agent turns</text>
        </g>
        <line x1={ax + aw + 4} y1={routerMid} x2={bx - 2} y2={routerMid} className="ma-wire" />
        {turns.map((t, i) => (
          <circle key={t.text} cx={ax + aw + 4} cy={routerMid} r={2.6} className="ma-dot" style={{ "--i": i, "--dx": `${bx - ax - aw - 6}px` }} />
        ))}
        <rect x={bx} y={30} width={bw} height={62} rx={12} className="ma-node" />
        <image href={logoSrc("vllm-sr")} x={bx + 12} y={39} width={14} height={14} />
        <text x={bx + 31} y={50} className="ma-title" style={{ fontSize: g.font + 0.5 }}>Router</text>
        <text x={bx + 12} y={70} className="ma-muted" style={{ fontSize: g.small }}>reads</text>
        {turns.map((t, i) => (
          <text key={t.text} x={bx + 44} y={70} className="ma-read" style={{ "--i": i, fontSize: g.small + 0.5 }} data-i={i}>{t.reading}</text>
        ))}
        <text x={bx + 12} y={84} className="ma-muted" style={{ fontSize: g.small }}>remembers</text>
        {turns.map((t, i) => (
          <circle key={t.text} cx={bx + (g.models ? 74 : 70) + i * 9} cy={81} r={2.6} className={`ma-mem ma-mem-${i}`} />
        ))}
        {levels.map((l, i) => (
          <path key={l.id} d={curve(bx + bw + 2, routerMid, cx - 2, rowY(i, levelTop) + g.rowH / 2)} className="ma-wire" fill="none" />
        ))}
        {turns.map((t, i) => (
          <path key={t.text} d={curve(bx + bw + 2, routerMid, cx - 2, rowY(levelIndex[t.level] ?? 0, levelTop) + g.rowH / 2)} className="ma-wire-on" fill="none" style={{ "--i": i }} data-i={i} />
        ))}
        {levels.map((l, i) => (
          <g key={l.id}>
            <rect x={cx} y={rowY(i, levelTop)} width={cw} height={g.rowH} rx={g.rowH / 2} className="ma-row" />
            <text x={cx + 10} y={rowY(i, levelTop) + 12.5} className="ma-label" style={{ fontSize: g.small + 1 }}>{l.title}</text>
            {l.model && (
              <foreignObject x={g.models ? cx + 60 : cx + cw - 22} y={rowY(i, levelTop)} width={g.models ? cw - 66 : 16} height={g.rowH}>
                <div className="ma-model" style={{ fontSize: g.small + 0.5 }}>
                  {l.model.logo && <Logo id={l.model.logo} size={11} />}
                  {g.models && <span className="truncate">{l.model.title}</span>}
                </div>
              </foreignObject>
            )}
          </g>
        ))}
        {turns.map((t, i) => (
          <rect key={t.text} x={cx} y={rowY(levelIndex[t.level] ?? 0, levelTop)} width={cw} height={g.rowH} rx={g.rowH / 2} className="ma-pick" style={{ "--i": i }} data-i={i} />
        ))}
      </g>

      <line x1={ax} y1={116} x2={cx + cw} y2={116} className="ma-divider" />

      {/* Engine mode */}
      <g className={`ma-lane ${mode === "engine" ? "ma-active" : ""}`}>
        <text x={ax} y={134} className="ma-caption">Engine mode</text>
        <rect x={ax} y={150} width={aw} height={50} rx={12} className="ma-node" />
        <Plug x={ax + 11} y={159} width={13} height={13} className="ma-icon" aria-hidden />
        <text x={ax + 29} y={170} className="ma-title" style={{ fontSize: g.small + 1 }}>{g.asker}</text>
        {engine.requests.map((r, i) => (
          <text key={r.kind} x={ax + 11} y={189} className="ma-req" style={{ "--i": i, fontSize: g.small }} data-i={i}>{r.text}</text>
        ))}
        <line x1={ax + aw + 4} y1={engineMid} x2={bx - 2} y2={engineMid} className="ma-wire" />
        {engine.requests.map((r, i) => (
          <circle key={r.kind} cx={ax + aw + 4} cy={engineMid} r={2.6} className="ma-edot" style={{ "--i": i, "--dx": `${bx - ax - aw - 6}px` }} />
        ))}
        <rect x={bx} y={150} width={bw} height={50} rx={12} className="ma-node" />
        {engine.requests.map((r, i) => (
          <rect key={r.kind} x={bx} y={150} width={bw} height={50} rx={12} className="ma-pulse" style={{ "--i": i }} />
        ))}
        <image href={logoSrc("vllm-sr")} x={bx + 12} y={159} width={14} height={14} />
        {engine.requests.map((r, i) => (
          <text key={r.kind} x={bx + 31} y={170} className="ma-req ma-title ma-mono" style={{ "--i": i, fontSize: g.font }} data-i={i}>{String(r.model || "").split("/").pop()}</text>
        ))}
        <text x={bx + 12} y={189} className="ma-muted" style={{ fontSize: g.small }}>decision model</text>
        {engine.requests.map((r, i) => (
          <path key={r.kind} d={curve(bx + bw + 2, engineMid, cx - 2, rowY(i, outTop) + g.rowH / 2)} className="ma-wire" fill="none" />
        ))}
        {engine.requests.map((r, i) => (
          <g key={r.kind}>
            <rect x={cx} y={rowY(i, outTop)} width={cw} height={g.rowH} rx={g.rowH / 2} className="ma-row" />
            <rect x={cx} y={rowY(i, outTop)} width={cw} height={g.rowH} rx={g.rowH / 2} className="ma-out" style={{ "--i": i }} data-i={i} />
            <text x={cx + 10} y={rowY(i, outTop) + 12.5} className="ma-kind" style={{ fontSize: g.small - 0.5 }}>{r.kind}</text>
            <text x={cx + g.valueX} y={rowY(i, outTop) + 12.5} className="ma-value" style={{ fontSize: g.small + 0.5 }}>{g.models ? r.value : r.short || r.value}</text>
          </g>
        ))}
      </g>
    </svg>
  );
}

export function ModeAnimation({ mode = "router", levels, turns, engine }) {
  const model = engine.requests[0]?.model.split("/").pop();
  const kinds = engine.requests.map((r) => `a ${r.kind}`);
  const label = "Router mode: an agent's turns reach the Router, where System One reads each and memory remembers the session, then each goes to a model among the levels. "
    + `Engine mode: an app or gateway asks ${model ? `the decision model ${model}` : "a decision model"} and gets answers back`
    + `${kinds.length ? `: ${kinds.length > 1 ? `${kinds.slice(0, -1).join(", ")} and ${kinds.at(-1)}` : kinds[0]}` : ""}.`;
  return (
    <div className="ma rounded-2xl border border-border bg-card/60 p-3 sm:p-4" role="img" aria-label={label} data-mode={mode}>
      <div className="hidden sm:block"><Lanes g={WIDE} mode={mode} levels={levels} turns={turns} engine={engine} /></div>
      <div className="sm:hidden"><Lanes g={NARROW} mode={mode} levels={levels} turns={turns} engine={engine} /></div>
    </div>
  );
}
