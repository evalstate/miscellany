<script setup lang="ts">
// What "code mode" changes in a harness, drawn from one real run.
//
// stage 0  Direct tool calling: every connected tool's definition sits in the
//          model's context, and each call is its own model turn.
// stage 1  Code mode: one sandbox tool in context. The model searches the
//          connected tools and gets typed function stubs back.
// stage 2  The model writes one script. The sandbox makes the calls
//          (asyncio.gather) and prints one result.
// stage 3  The tally for this run.
//
// Usage:   <CodeModeAnim :stage="$clicks" />   with `clicks: 3` in frontmatter.
//
// Data: prompt v2:cq-1213 from
//   hf-mcp-tool-optimisations/launch-animation/data/traces.contested119.fa-on.terra.json
// (119 tools connected: 40 Hugging Face + 46 GitHub + 25 Playwright +
// 8 Cloudflare; fast-agent, gpt-6.1-terra). Real: the prompt, the search query,
// "showing 10 of 29 matches", the ten hits and their positions in the tool
// list, the five calls, "Script completed in 2.26s (5 calls)", 3 model calls,
// the first sentence of the answer.
// Liberties: the `huggingface__` prefix is dropped from function names and
// call arguments are elided with "…". Lane speeds are not measured.
// Stage 0 is a schematic of the same five calls made one per turn. It is NOT
// a measured legacy run: say so on the slide (the caption below does).
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { useIsSlideActive } from "@slidev/client";

const props = withDefaults(defineProps<{ stage?: number }>(), { stage: 0 });
const s = computed(() => Math.max(0, Math.min(3, Math.floor(props.stage))));

const SERVERS = [
  { name: "Hugging Face", n: 40 },
  { name: "GitHub", n: 46 },
  { name: "Playwright", n: 25 },
  { name: "Cloudflare", n: 8 },
];
const TOTAL = 119;
// Positions of the ten search hits within the 40 Hugging Face tools (tools.json order).
// in the order the search returned them
const HIT_LIST: [number, string][] = [
  [10, "hf_repo_info"],
  [20, "hf_paper_get"],
  [14, "hf_repo_read_image"],
  [7, "hf_filter_values"],
  [12, "hf_repo_paths_info"],
  [4, "hf_trending"],
  [0, "hf_models_search"],
  [13, "hf_repo_read_text"],
  [11, "hf_repo_list_files"],
  [1, "hf_datasets_search"],
];
const HITS = new Map(HIT_LIST);
const STUBS = HIT_LIST.map(([, name]) => name);
const CALLED = new Set(["hf_repo_info", "hf_repo_list_files", "hf_repo_read_text"]);
const CALLS = [
  { fn: "hf_repo_info", args: "(repos=[…both], fields=[…])", speed: 1 },
  { fn: "hf_repo_list_files", args: '(repo="…1.5B-Instruct")', speed: 0.78 },
  { fn: "hf_repo_list_files", args: '(repo="…3B-Instruct")', speed: 0.84 },
  { fn: "hf_repo_read_text", args: '(uri="…1.5B…/README.md")', speed: 0.62 },
  { fn: "hf_repo_read_text", args: '(uri="…3B…/README.md")', speed: 0.68 },
];
const CALL_CELL = [10, 11, 11, 13, 13]; // which Hugging Face cell each call uses
const QUERY = 'await search_tools(query="model details metadata files language", server="huggingface", limit=10)';

// Seconds. One loop per stage; the still frame (slide not active, or reduced
// motion) is the finished state.
const LOOP = [7.2, 6.4, 5.6, 0];
const active = useIsSlideActive();
const t = ref(999);
let raf = 0;
let last = 0;
let still = false;

const span = (a: number, b: number) => Math.min(1, Math.max(0, (t.value - a) / Math.max(0.001, b - a)));

// stage 0: five calls, one after another
const turn = (i: number) => span(0.4 + i * 1.0, 1.3 + i * 1.0);
const turns = computed(() => {
  let n = 0;
  for (let i = 0; i < 5; i++) if (turn(i) > 0) n++;
  return n + (turn(4) >= 1 ? 1 : 0); // the last turn writes the answer
});
// stage 1: type the query, sweep the tools, stubs land in context
const typed = computed(() => QUERY.slice(0, Math.round(span(0.3, 1.7) * QUERY.length)));
const sweep = computed(() => span(1.8, 3.0));
const stubs = computed(() => (s.value > 1 ? STUBS.length : Math.round(span(3.0, 3.9) * STUBS.length)));
// stage 2: five calls at once
const lane = (i: number) => (s.value > 2 ? 1 : span(0.5, 0.5 + 1.7 / CALLS[i].speed));
const scriptDone = computed(() => s.value > 2 || CALLS.every((_, i) => lane(i) >= 1));

function cellClass(server: number, i: number) {
  if (server !== 0) return { swept: s.value === 1 && sweep.value > 0 && sweep.value < 1 && Math.abs(sweep.value - (server + 0.5) / 4) < 0.14 };
  if (s.value === 0) return { busy: CALL_CELL.some((c, k) => c === i && turn(k) > 0 && turn(k) < 1) };
  const hit = HITS.has(i) && (s.value > 1 || sweep.value > (i / 40) * 0.25);
  const busy = s.value === 2 && CALL_CELL.some((c, k) => c === i && lane(k) > 0 && lane(k) < 1);
  return { hit, busy, called: s.value === 3 && CALLED.has(HITS.get(i) ?? "") };
}

function tick(now: number) {
  raf = 0;
  if (!active.value || still) return;
  t.value += Math.min(0.1, (now - last) / 1000);
  last = now;
  const loop = LOOP[s.value];
  if (loop && t.value >= loop) t.value = 0;
  raf = requestAnimationFrame(tick);
}
function run() {
  cancelAnimationFrame(raf);
  raf = 0;
  if (active.value && !still && LOOP[s.value]) {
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
watch([active, s], run);
onBeforeUnmount(() => cancelAnimationFrame(raf));

const CAPTIONS = [
  "Schematic: the same five calls made one per model turn. Every definition is sent with every request.",
  "The model sees one tool. It searches the 119 and gets ten typed function stubs back.",
  "One script, five calls. The sandbox makes them and prints one result back to the model.",
  "Three model calls for this prompt: search, script, answer.",
];
</script>

<template>
  <div class="cm" :class="`cm--s${s}`" role="img" :aria-label="CAPTIONS[s]">
    <div class="cm-grid">
      <!-- What the model is sent -->
      <div class="cm-col">
        <strong class="cm-h">Model context</strong>
        <template v-if="s === 0">
          <div class="cm-cells cm-cells--ctx" aria-hidden="true"><i v-for="n in TOTAL" :key="n" /></div>
          <p class="cm-count"><b>{{ TOTAL }}</b> tool definitions</p>
          <div class="cm-results">
            <span v-for="(c, i) in CALLS" :key="i" :class="{ on: turn(i) >= 1 }">result {{ i + 1 }} · {{ c.fn }}</span>
          </div>
        </template>
        <template v-else>
          <div class="cm-one"><i aria-hidden="true" /><code>exec_sandbox</code></div>
          <p class="cm-count"><b>1</b> tool definition</p>
          <div class="cm-stubs">
            <code v-for="(name, i) in STUBS" :key="name" :class="{ on: i < stubs, called: s > 1 && CALLED.has(name) }">{{ name }}</code>
          </div>
          <div class="cm-results">
            <span :class="{ on: scriptDone && s > 1 }">result · script output</span>
          </div>
        </template>
      </div>

      <!-- What happens between the model and the tools -->
      <div class="cm-mid">
        <template v-if="s === 0">
          <strong class="cm-h">One call per model turn</strong>
          <div class="cm-turns">
            <div v-for="(c, i) in CALLS" :key="i" class="cm-turn" :class="{ on: turn(i) > 0, done: turn(i) >= 1 }">
              <b :style="{ width: `${turn(i) * 100}%` }" />
              <span>turn {{ i + 1 }}</span><code>{{ c.fn }}</code>
            </div>
            <div class="cm-turn cm-turn--answer" :class="{ on: turn(4) >= 1, done: turn(4) >= 1 }">
              <span>turn 6</span><em>answer</em>
            </div>
          </div>
          <p class="cm-count cm-count--mid"><b>{{ turns }}</b> model {{ turns === 1 ? "turn" : "turns" }}</p>
        </template>

        <template v-else>
          <strong class="cm-h">{{ s === 1 ? "Search the tools" : "Sandbox" }}</strong>
          <div class="cm-term">
            <template v-if="s === 1">
              <p class="cm-code"><span class="cm-prompt">❯ </span>{{ typed }}<span v-if="typed.length < QUERY.length" class="cm-caret" /></p>
              <p class="cm-out" :class="{ on: sweep >= 1 }"># search_tools: showing 10 of 29 matches</p>
            </template>
            <template v-else>
              <p class="cm-code">results = await asyncio.gather(</p>
              <p v-for="(c, i) in CALLS" :key="i" class="cm-code cm-lane" :class="{ done: lane(i) >= 1 }">
                <b :style="{ width: `${lane(i) * 100}%` }" /><span>&nbsp;{{ c.fn }}{{ c.args }},</span>
              </p>
              <p class="cm-code">)</p>
              <p class="cm-code">for r in results: print(r)</p>
              <p class="cm-out" :class="{ on: scriptDone }">Script completed in 2.26s (5 calls)</p>
            </template>
          </div>
          <p v-if="s === 3" class="cm-answer">“Both models support Russian, according to their model cards.”</p>
        </template>
      </div>

      <!-- What is connected -->
      <div class="cm-col cm-col--tools">
        <strong class="cm-h">Connected tools</strong>
        <div v-for="(srv, k) in SERVERS" :key="srv.name" class="cm-server">
          <span>{{ srv.name }} <b>{{ srv.n }}</b></span>
          <div class="cm-cells" aria-hidden="true"><i v-for="n in srv.n" :key="n" :class="cellClass(k, n - 1)" /></div>
        </div>
      </div>
    </div>

    <div v-if="s === 3" class="cm-tally">
      <div><b>3</b><span>model calls</span></div>
      <div><b>6</b><span>tool calls, in 2 scripts</span></div>
      <div><b>1 of 119</b><span>in context</span></div>
    </div>
    <p v-else class="cm-caption">{{ CAPTIONS[s] }}</p>
  </div>
</template>

<style scoped>
.cm {
  --cm-dur: 200ms;
  display: flex;
  flex-direction: column;
  gap: 10px;
  font-family: var(--font-read);
  color: var(--petrol);
}
.cm-grid {
  display: grid;
  grid-template-columns: 232px 1fr 226px;
  grid-template-rows: minmax(0, 1fr);
  gap: 16px;
  height: 306px;
}
.cm-col,
.cm-mid {
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
  min-height: 0;
  overflow: hidden;
  padding: 10px 14px;
  border: 2px solid var(--petrol);
  border-radius: 14px;
  background: var(--paper);
}
.cm-col--tools { background: var(--ivory-deep); }
.cm-h {
  font: 900 19px/1.1 var(--font-voice);
  letter-spacing: -0.035em;
}
.cm-count { margin: 0; font-size: 14px; line-height: 1.2; color: var(--text-muted); }
.cm-count b { font: 900 20px/1 var(--font-read); font-variant-numeric: tabular-nums; color: var(--petrol); margin-right: 3px; }
.cm-count--mid { margin-top: auto; }

/* tool cells: one square per tool */
.cm-cells { display: flex; flex-wrap: wrap; gap: 3px; }
.cm-cells i {
  width: 10px;
  height: 10px;
  border: 2px solid var(--petrol);
  border-radius: 2px;
  background: var(--paper);
  transition: background-color var(--cm-dur) cubic-bezier(0.2, 0.7, 0.2, 1);
}
.cm-cells--ctx i { background: var(--petrol); }
.cm--s1 .cm-col--tools .cm-cells i,
.cm--s2 .cm-col--tools .cm-cells i,
.cm--s3 .cm-col--tools .cm-cells i { border-color: var(--petrol-tint); }
.cm-col--tools .cm-cells i.swept { background: var(--petrol-tint); }
.cm-col--tools .cm-cells i.hit { border-color: var(--teal); background: var(--teal); }
.cm-col--tools .cm-cells i.called { border-color: var(--petrol); background: var(--petrol); }
.cm-col--tools .cm-cells i.busy { border-color: var(--orange); background: var(--orange); }
.cm-server { display: flex; flex-direction: column; gap: 3px; }
.cm-server span { font-size: 13px; font-weight: 600; line-height: 1.2; }
.cm-server b { font-weight: 900; font-variant-numeric: tabular-nums; }

/* code mode: the one definition, then the stubs the search returned */
.cm-one { display: flex; align-items: center; gap: 8px; }
.cm-one i { width: 10px; height: 10px; border-radius: 2px; background: var(--petrol); }
.cm-one code,
.cm-stubs code,
.cm-turn code { font: 500 13px/1.2 var(--font-code); background: none; padding: 0; color: var(--petrol); }
.cm-stubs { display: flex; flex-direction: column; gap: 1px; padding-top: 6px; border-top: 2px solid var(--line); }
.cm-stubs code { opacity: 0; transition: opacity var(--cm-dur); }
.cm-stubs code.on { opacity: 1; }
.cm-stubs code.called { color: var(--teal); font-weight: 600; }
.cm-results { display: flex; flex-direction: column; gap: 3px; margin-top: auto; }
.cm-results span {
  padding: 2px 8px;
  border-radius: 6px;
  background: var(--ivory-deep);
  font: 500 12px/1.3 var(--font-code);
  opacity: 0;
  transition: opacity var(--cm-dur);
}
.cm-results span.on { opacity: 1; }

/* stage 0: one row per model turn */
.cm-turns { display: flex; flex-direction: column; gap: 6px; }
.cm-turn {
  position: relative;
  display: flex;
  align-items: center;
  gap: 12px;
  height: 30px;
  padding: 0 10px;
  border: 2px solid var(--line);
  border-radius: 6px;
  overflow: hidden;
  font-size: 13px;
  font-weight: 600;
  color: var(--text-muted);
}
.cm-turn.on { border-color: var(--petrol); color: var(--petrol); }
.cm-turn > b { position: absolute; inset: 0 auto 0 0; background: var(--petrol-tint); }
.cm-turn > span,
.cm-turn > code,
.cm-turn > em { position: relative; }
.cm-turn > span { width: 46px; font-variant-numeric: tabular-nums; }
.cm-turn em { font-style: normal; }
.cm-turn--answer.on { background: var(--petrol); color: var(--ivory); }

/* stages 1 to 3: petrol terminal inset */
.cm-term {
  flex: 1;
  min-height: 0;
  padding: 10px 12px;
  border-radius: 10px;
  background: var(--petrol);
  color: var(--ivory);
  overflow: hidden;
}
.cm-term p { margin: 0; }
.cm-code { font: 500 12px/1.55 var(--font-code); white-space: pre-wrap; overflow-wrap: anywhere; }
.cm-prompt { color: rgba(255, 247, 232, 0.72); }
.cm-caret { display: inline-block; width: 7px; height: 14px; margin-left: 1px; vertical-align: -2px; background: var(--ivory); }
.cm-out { margin-top: 8px !important; font: 500 12.5px/1.5 var(--font-code); color: rgba(255, 247, 232, 0.78); opacity: 0; transition: opacity var(--cm-dur); }
.cm-out.on { opacity: 1; }
.cm-lane { position: relative; white-space: nowrap; overflow: hidden; }
.cm-lane > b { position: absolute; inset: 1px auto 1px 0; border-radius: 3px; background: var(--petrol-2); }
.cm-lane.done > b { background: var(--teal); }
.cm-lane > span { position: relative; }
.cm-answer { margin: 0; font-size: 14px; font-weight: 600; line-height: 1.3; }

.cm-caption { margin: 0; min-height: 34px; font-size: 17px; font-weight: 600; line-height: 1.25; }
.cm-tally { display: grid; grid-template-columns: 232px 1fr 226px; gap: 16px; min-height: 34px; align-items: baseline; }
.cm-tally div { display: flex; align-items: baseline; gap: 8px; }
.cm-tally b { font: 900 28px/1 var(--font-read); letter-spacing: -0.035em; font-variant-numeric: tabular-nums; white-space: nowrap; }
.cm-tally span { font-size: 15px; line-height: 1.2; white-space: nowrap; color: var(--text-muted); }

@media (prefers-reduced-motion: reduce) {
  .cm-cells i, .cm-stubs code, .cm-results span, .cm-out { transition: none; }
}
</style>
