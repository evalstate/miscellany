<script setup lang="ts">
// The live-demo pipeline, drawn as one ~8 s loop:
//   1. Snapshot the Hub   capture_tabular_snapshot / run_cell.sh write
//                         oracle_snapshot.json once, before the run.
//   2. Fan out on HF Jobs 80 Harbor trials on hf-sandbox at concurrency 80,
//                         119 tools connected in each (40 live HF MCP + 46
//                         GitHub + 25 Playwright + 8 Cloudflare distractors).
//   3. Scan & grade       HfMcpDetVerifier v4: atif-scan unpack, Hub grounding
//                         gate, oracle diff. No LLM judge.
//
// Real (hf-mcp-tool-optimisations/tool-search/harbor README.md, COHORTS.md,
// audit/RESCORE.v4.md, audit/DET92-CLEAN-01078-REPORT.md): the tool counts,
// 133 ms in-container CLI cold start (133–146 ms, rounded down), 0 / 592
// negative-control false passes, file names, pylit / jslit.
// Schematic: cell timings, which cells flash orange, and the counters. No
// result is shown here on purpose: results come from the live dashboard.
//
// The still frame (slide not active, or prefers-reduced-motion) is the
// finished state.
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { useIsSlideActive } from "@slidev/client";

const LOOP = 8;
const N = 80;
const active = useIsSlideActive();
const t = ref(999);
let raf = 0;
let last = 0;
let still = false;

const span = (a: number, b: number) => Math.min(1, Math.max(0, (t.value - a) / Math.max(0.001, b - a)));
const within = (a: number, b: number) => t.value >= a && t.value < b;
// deterministic 0..1 per index, so every loop looks the same
const rnd = (i: number, k: number) => {
  const x = Math.sin(i * 127.1 + k * 311.7) * 43758.5453;
  return x - Math.floor(x);
};

// ---- 1. snapshot ----
const TARGETS = ["models", "datasets", "collections", "people"];
const captured = (i: number) => t.value >= 0.15 + i * 0.16;
const capturing = (i: number) => within(0.15 + i * 0.16, 0.45 + i * 0.16);
const locked = computed(() => t.value >= 0.9);
const lockPulse = computed(() => span(0.9, 1.5)); // 0..1 once per loop
// the live Hub never stops moving: a small wobble per target
const drift = (i: number) => {
  const tt = t.value > 900 ? 2.2 : t.value;
  return 38 + 26 * (0.5 + 0.5 * Math.sin(tt * (1.7 + i * 0.45) + i * 2.1)) + 14 * rnd(i, Math.floor(tt * 2.5));
};

// ---- 2. fan-out ----
const FLAG = new Set([13, 37, 58, 66]); // schematic: a distractor call, flagged later by the scan
const cells = Array.from({ length: N }, (_, i) => {
  const start = 1.3 + rnd(i, 1) * 0.22; // all 80 at once
  const end = 2.7 + rnd(i, 2) * 2.7;
  return { start, end, flagAt: start + (end - start) * (0.35 + rnd(i, 3) * 0.3) };
});
const cellState = (i: number) => {
  const c = cells[i];
  if (t.value < c.start) return "queued";
  if (t.value >= c.end) return "done";
  if (FLAG.has(i) && within(c.flagAt, c.flagAt + 0.55)) return "flag";
  return "run";
};
const cellFill = (i: number) => `${Math.round(span(cells[i].start, cells[i].end) * 100)}%`;
const countAt = (lag: number) => cells.reduce((n, c) => n + (t.value >= c.end + lag ? 1 : 0), 0);
const running = computed(() => cells.reduce((n, c) => n + (t.value >= c.start && t.value < c.end ? 1 : 0), 0));
const done = computed(() => countAt(0));
const flagSeen = computed(() => [...FLAG].some((i) => t.value >= cells[i].flagAt));

const SERVERS = [
  { name: "HF MCP", n: 40, live: true },
  { name: "GitHub", n: 46, live: false },
  { name: "Playwright", n: 25, live: false },
  { name: "Cloudflare", n: 8, live: false },
];

// ---- 3. scan & grade: each gate trails the one before ----
const gates = computed(() => [countAt(0.3), countAt(0.65), countAt(1.0)]);
const emitted = computed(() => gates.value[2] >= N);

// ---- connectors ----
const pkt1 = computed(() => span(0.95, 1.35));
const streaming = computed(() => done.value > 0 && gates.value[0] < N);
const lane = computed(() => span(1.0, 2.6)); // the snapshot reaches the verifier before the first trace

function tick(now: number) {
  raf = 0;
  if (!active.value || still) return;
  t.value += Math.min(0.1, (now - last) / 1000);
  last = now;
  if (t.value >= LOOP) t.value = 0;
  raf = requestAnimationFrame(tick);
}
function run() {
  cancelAnimationFrame(raf);
  raf = 0;
  if (active.value && !still) {
    t.value = 0;
    last = performance.now();
    raf = requestAnimationFrame(tick);
  } else {
    t.value = 999;
  }
}
onMounted(() => {
  still = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
  run();
});
watch(active, run);
onBeforeUnmount(() => cancelAnimationFrame(raf));
</script>

<template>
  <div
    class="sd"
    role="img"
    aria-label="Snapshot the Hub once, fan 80 Harbor sandboxes out on HF Jobs with 119 tools each, then scan and grade every trace with atif-scan, a Hub grounding gate and an oracle diff, with no LLM judge."
  >
    <div class="sd-flow">
      <!-- 1. Snapshot -->
      <section class="sd-p sd-p--snap">
        <h3>1. Snapshot the Hub</h3>
        <div class="sd-live">
          <div v-for="(name, i) in TARGETS" :key="name" class="sd-target" :class="{ on: captured(i), now: capturing(i) }">
            <code>{{ name }}</code>
            <span class="sd-drift" aria-hidden="true"><b :style="{ width: `${drift(i)}%` }" /></span>
          </div>
        </div>
        <p class="sd-note sd-note--mid">Live Hub: likes, downloads and edits keep moving.</p>
        <div class="sd-snap" :class="{ locked }">
          <div class="sd-snap-head">
            <code>oracle_snapshot.json</code>
            <span class="sd-lock" aria-hidden="true">
              <i class="sd-lock-ring" :style="{ transform: `scale(${1 + lockPulse * 0.7})`, opacity: lockPulse > 0 && lockPulse < 1 ? 1 - lockPulse : 0 }" />
              <svg viewBox="0 0 20 20" width="20" height="20">
                <path :d="locked ? 'M6 9V6.5a4 4 0 0 1 8 0V9' : 'M6 9V6.5a4 4 0 0 1 8 0V5'" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" />
                <rect x="4" y="9" width="12" height="9" rx="2" fill="currentColor" />
              </svg>
            </span>
          </div>
          <div class="sd-snap-rows">
            <span :class="{ on: t >= 0.5 }"><i />inline facts</span>
            <span :class="{ on: t >= 0.75 }"><i />CSV primary keys</span>
          </div>
        </div>
        <p class="sd-note">Captured once, before the run, so drift cannot change a grade.</p>
      </section>

      <div class="sd-link" aria-hidden="true">
        <i class="sd-link-line" />
        <b class="sd-pkt" :style="{ left: `${pkt1 * 100}%`, opacity: pkt1 > 0 && pkt1 < 1 ? 1 : 0 }" />
      </div>

      <!-- 2. Fan out -->
      <section class="sd-p sd-p--jobs">
        <h3>2. Fan out on HF Jobs</h3>
        <p class="sd-sub"><b>80</b> Harbor sandboxes · <code>hf-sandbox</code> · concurrency 80</p>
        <div class="sd-cells" aria-hidden="true">
          <i v-for="(c, i) in cells" :key="i" :class="`is-${cellState(i)}`"><b :style="{ width: cellFill(i) }" /></i>
        </div>
        <div class="sd-status">
          <span><b>133 ms</b> CLI cold start · web search off</span>
          <span class="sd-status-n"><b>{{ done }}</b> / 80 done</span>
        </div>
        <div class="sd-tools">
          <p><b>119</b> tools each: <b>40</b> live HF MCP + <b>79</b> distractors</p>
          <div class="sd-toolbar" aria-hidden="true">
            <i v-for="s in SERVERS" :key="s.name" :class="{ live: s.live }" :style="{ flexGrow: s.n }" />
          </div>
          <div class="sd-legend">
            <span v-for="s in SERVERS" :key="s.name" :class="{ live: s.live }"><i aria-hidden="true" />{{ s.name }} {{ s.n }}</span>
          </div>
        </div>
        <p class="sd-out" :class="{ on: streaming || t > 900 }">
          <span>{{ running > 0 ? `${running} running` : done >= 80 ? "all traces in" : "queued" }}</span>
          <code>ATIF trace + result.csv</code>
        </p>
      </section>

      <div class="sd-link sd-link--stream" :class="{ on: streaming }" aria-hidden="true">
        <i class="sd-link-line" />
        <b v-for="k in 2" :key="k" class="sd-pkt sd-pkt--loop" :style="{ animationDelay: `${(k - 1) * 0.3}s` }" />
      </div>

      <!-- 3. Scan & grade -->
      <section class="sd-p sd-p--grade">
        <h3>3. Scan &amp; grade</h3>
        <div class="sd-gate" :class="{ on: gates[0] > 0, full: gates[0] >= 80 }">
          <div class="sd-gate-head"><strong><code>atif-scan</code> AST unpack</strong><em>{{ gates[0] }} / 80</em></div>
          <p>Parses <code>exec_sandbox</code> scripts (<code>pylit</code>, <code>jslit</code>), any harness. <span class="sd-flag" :class="{ on: flagSeen }">Counts distractor calls.</span></p>
          <div class="sd-bar"><b :style="{ width: `${(gates[0] / 80) * 100}%` }" /></div>
        </div>
        <div class="sd-gate" :class="{ on: gates[1] > 0, full: gates[1] >= 80 }">
          <div class="sd-gate-head"><strong>Hub grounding gate</strong><em>{{ gates[1] }} / 80</em></div>
          <p>Answer must be in a real MCP observation. <b>0 / 592</b> negative-control false passes.</p>
          <div class="sd-bar"><b :style="{ width: `${(gates[1] / 80) * 100}%` }" /></div>
        </div>
        <div class="sd-gate" :class="{ on: gates[2] > 0, full: gates[2] >= 80 }">
          <div class="sd-gate-head"><strong>Oracle diff</strong><em>{{ gates[2] }} / 80</em></div>
          <p>Inline answers and CSV row F1 against the snapshot. <b>0</b> LLM judge calls.</p>
          <div class="sd-bar"><b :style="{ width: `${(gates[2] / 80) * 100}%` }" /></div>
        </div>
        <div class="sd-emit" :class="{ on: emitted }">
          <code>reward.json</code>
          <span>reward + cost, live</span>
        </div>
      </section>

      <!-- the snapshot goes to the verifier, not the sandboxes -->
      <div class="sd-lane" aria-hidden="true">
        <i class="sd-lane-line" />
        <i class="sd-lane-head" />
        <b class="sd-pkt sd-pkt--lane" :style="{ left: `${lane * 100}%`, opacity: lane > 0 && lane < 1 ? 1 : 0 }" />
        <span>pinned snapshot goes to the verifier</span>
      </div>
    </div>

    <p class="sd-bridge">A containerised task + a trace-grounded, zero-false-pass verifier is already an RL environment.</p>
  </div>
</template>

<style scoped>
.sd,
.sd * {
  box-sizing: border-box;
}
.sd {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin-bottom: 8px;
  font-variant-numeric: tabular-nums;
}
.sd-flow {
  position: relative;
  display: grid;
  grid-template-columns: 220px 24px minmax(0, 1fr) 24px 272px;
  grid-template-rows: minmax(0, 1fr);
  height: 306px;
  padding-bottom: 16px;
}
.sd-p {
  display: flex;
  flex-direction: column;
  min-width: 0;
  padding: 8px 12px 9px;
  overflow: hidden;
  border: 2px solid var(--petrol);
  border-radius: var(--radius-lg);
  background: var(--paper);
}
.sd .sd-p h3 {
  font-size: 18px;
  line-height: 1.1;
  margin: 0 0 6px;
}
.sd .sd-p p {
  margin: 0;
}
.sd code {
  font: 500 11.5px/1.2 var(--font-code);
  background: none;
  color: inherit;
  padding: 0;
}
.sd-note {
  font-size: 12px;
  line-height: 1.3;
  color: var(--text-muted);
}
.sd-note--mid {
  margin: 4px 0 5px !important;
}

/* ---- 1. snapshot ---- */
.sd-live {
  display: grid;
  gap: 3px;
}
.sd-target {
  display: grid;
  grid-template-columns: 78px 1fr;
  align-items: center;
  gap: 8px;
  padding: 2px 8px;
  border: 2px solid var(--line);
  border-radius: var(--radius-sm);
  background: var(--ivory);
  transition: border-color 0.15s, background 0.15s;
}
.sd-target.on {
  border-color: var(--petrol);
}
.sd-target.now {
  background: var(--ivory-deep);
  border-color: var(--teal);
}
.sd-drift {
  height: 6px;
  border-radius: 3px;
  background: var(--ivory-deep);
  overflow: hidden;
}
.sd-drift b {
  display: block;
  height: 100%;
  background: var(--teal);
  transition: width 0.35s linear;
}
.sd-snap {
  padding: 6px 10px 7px;
  border-radius: var(--radius-md);
  background: var(--petrol);
  color: var(--ivory);
  margin-bottom: 5px;
}
.sd-snap-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.sd-snap-head code {
  font-size: 12px;
  font-weight: 500;
}
.sd-lock {
  position: relative;
  display: grid;
  place-items: center;
  width: 20px;
  height: 20px;
  color: var(--ivory);
  opacity: 0.55;
}
.sd-snap.locked .sd-lock {
  opacity: 1;
}
.sd-lock-ring {
  position: absolute;
  inset: -3px;
  border: 2px solid var(--ivory);
  border-radius: 50%;
}
.sd-snap-rows {
  display: grid;
  gap: 3px;
  margin-top: 5px;
  font: 500 12px/1.2 var(--font-code);
}
.sd-snap-rows span {
  display: flex;
  align-items: center;
  gap: 7px;
  opacity: 0.35;
  transition: opacity 0.2s;
}
.sd-snap-rows span.on {
  opacity: 1;
}
.sd-snap-rows i {
  width: 8px;
  height: 8px;
  border-radius: 2px;
  background: var(--ivory);
}

/* ---- 2. fan-out ---- */
.sd-p--jobs {
  background: var(--petrol);
  color: var(--ivory);
}
.sd-sub {
  font-size: 12px;
  line-height: 1.2;
  white-space: nowrap;
  margin-bottom: 7px !important;
}
.sd-cells {
  display: grid;
  grid-template-columns: repeat(10, 1fr);
  grid-auto-rows: 10px;
  gap: 3px;
}
.sd-cells i {
  position: relative;
  border-radius: 3px;
  background: var(--petrol-2);
  overflow: hidden;
}
.sd-cells b {
  position: absolute;
  inset: 0 auto 0 0;
  background: var(--teal);
}
.sd-cells .is-queued b {
  width: 0 !important;
}
.sd-cells .is-flag b {
  background: var(--orange);
}
.sd-cells .is-done {
  background: var(--ivory);
}
.sd-cells .is-done b {
  display: none;
}
.sd-status {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  margin-top: 6px;
  font-size: 12px;
  line-height: 1.2;
  white-space: nowrap;
}
.sd-status-n {
  font-family: var(--font-code);
}
.sd-tools {
  margin-top: 7px;
  padding-top: 6px;
  border-top: 2px solid var(--petrol-2);
}
.sd-tools p {
  font-size: 12px;
  line-height: 1.2;
  white-space: nowrap;
}
.sd-toolbar {
  display: flex;
  gap: 2px;
  height: 9px;
  margin: 5px 0 4px;
}
.sd-toolbar i {
  flex-basis: 0;
  border-radius: 2px;
  background: var(--orange);
}
.sd-toolbar i.live,
.sd-legend span.live i {
  background: var(--ivory);
}
.sd-legend {
  display: flex;
  justify-content: space-between;
  font: 600 10.5px/1.2 var(--font-read);
  white-space: nowrap;
}
.sd-legend span {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.sd-legend i {
  width: 8px;
  height: 8px;
  border-radius: 2px;
  background: var(--orange);
}
.sd-out {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-top: auto !important;
  padding: 3px 8px;
  border-radius: var(--radius-sm);
  background: var(--petrol-2);
  font-size: 12px;
  line-height: 1.2;
}
.sd-out code::after {
  content: " →";
}

/* ---- connectors ---- */
.sd-link {
  position: relative;
  align-self: center;
  height: 12px;
  margin: 0 4px 0 3px;
}
.sd-link-line {
  position: absolute;
  left: 0;
  right: 5px;
  top: 5px;
  height: 2px;
  background: var(--petrol);
}
.sd-link::after {
  content: "";
  position: absolute;
  right: 0;
  top: 1px;
  border: 5px solid transparent;
  border-left: 7px solid var(--petrol);
  border-right: 0;
}
.sd-pkt {
  position: absolute;
  top: 2px;
  width: 8px;
  height: 8px;
  margin-left: -4px;
  border-radius: 2px;
  background: var(--teal);
}
.sd-pkt--loop {
  left: 0;
  opacity: 0;
}
.sd-link--stream.on .sd-pkt--loop {
  animation: sd-run 0.6s linear infinite;
}
@keyframes sd-run {
  0% { left: 0; opacity: 1; }
  90% { opacity: 1; }
  100% { left: 100%; opacity: 0; }
}
.sd-lane {
  position: absolute;
  left: 110px;
  right: 136px;
  bottom: 0;
  height: 16px;
}
.sd-lane-line {
  position: absolute;
  inset: 0 0 7px 0;
  border: 2px dashed var(--petrol);
  border-top: 0;
  border-radius: 0 0 10px 10px;
}
.sd-lane-head {
  position: absolute;
  right: -4px;
  top: -1px;
  border: 5px solid transparent;
  border-bottom: 7px solid var(--petrol);
  border-top: 0;
}
.sd-pkt--lane {
  top: auto;
  bottom: 4px;
  z-index: 1;
}
.sd-lane span {
  position: absolute;
  left: 50%;
  bottom: 0;
  transform: translateX(-50%);
  padding: 0 8px;
  background: var(--ivory);
  font: 600 12px/14px var(--font-read);
  white-space: nowrap;
}

/* ---- 3. scan & grade ---- */
.sd-p--grade {
  gap: 3px;
}
.sd .sd-p--grade h3 {
  margin-bottom: 0;
}
.sd-gate {
  padding: 3px 8px 4px;
  border: 2px solid var(--line);
  border-radius: var(--radius-sm);
  background: var(--ivory);
  transition: border-color 0.2s;
}
.sd-gate.on {
  border-color: var(--petrol);
}
.sd-gate-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 6px;
  white-space: nowrap;
}
.sd-gate strong {
  font: 800 13.5px/1.2 var(--font-read);
}
.sd-gate strong code {
  font-size: 12.5px;
  font-weight: 500;
}
.sd-gate-head em {
  font: 500 10.5px/1 var(--font-code);
  font-style: normal;
}
.sd-gate p {
  font-size: 11.5px;
  line-height: 1.22;
  margin: 1px 0 3px !important;
}
.sd-gate p code {
  font-size: 11px;
}
.sd-flag {
  white-space: nowrap;
  opacity: 0.45;
  transition: opacity 0.2s;
}
.sd-flag::before {
  content: "";
  display: inline-block;
  width: 7px;
  height: 7px;
  margin-right: 4px;
  border-radius: 2px;
  background: var(--orange);
}
.sd-flag.on {
  opacity: 1;
  font-weight: 700;
}
.sd-bar {
  height: 6px;
  border-radius: 3px;
  background: var(--ivory-deep);
  overflow: hidden;
}
.sd-bar b {
  display: block;
  height: 100%;
  background: var(--teal);
}
.sd-gate.full .sd-bar b {
  background: var(--petrol);
}
.sd-emit {
  flex: none;
  white-space: nowrap;
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-top: auto;
  padding: 3px 8px;
  border-radius: var(--radius-sm);
  background: var(--ivory-deep);
  font-size: 12px;
  line-height: 1.2;
  transition: background 0.2s, color 0.2s;
}
.sd-emit.on {
  background: var(--petrol);
  color: var(--ivory);
}

.sd .sd-bridge {
  margin: 0;
  font-size: 17px;
  line-height: 1.3;
  font-weight: 800;
  color: var(--petrol);
}
</style>
