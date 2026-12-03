<script setup lang="ts">
// Slide: "From multiplexers to 53 typed tools".
// Dark petrol ground. Background: the real legacy tool -> capability -> typed
// tool mapping drawn on a canvas with a slow camera glide and quiet pulses
// that follow real routes. The summary card sits on top, right of the legacy
// and capability columns. Single state, no clicks. Mapping data is from
// evalstate/hf-mcp-ptc-tools.
import { onBeforeUnmount, onMounted, ref, watch } from "vue";
import { useIsSlideActive } from "@slidev/client";

defineProps<{ heading?: string }>();
const active = useIsSlideActive();

// prettier-ignore
const NODES: [string, number][] = [["L:hf_fs",332.0],["L:hub_repo_details",629.0],["L:hub_repo_search",673.0],["L:create_repo",717.0],["L:dynamic_space",794.0],["L:hf_jobs",959.0],["L:hf_sandbox",1135.0],["L:hf_sandbox_exec",1201.0],["L:hf_sandbox_fs",1278.0],["L:hf_whoami",1355.0],["L:hf_fs_write",1388.0],["C:fs.ls.repo",79.0],["C:fs.ls.namespace",101.0],["C:fs.ls.buckets",123.0],["C:fs.ls.trending",145.0],["C:fs.find.repo",167.0],["C:fs.find.namespace",189.0],["C:fs.search.repos",211.0],["C:fs.search.spaces_semantic",233.0],["C:fs.search.collections",255.0],["C:fs.cat.text",277.0],["C:fs.attach",299.0],["C:fs.stat",321.0],["C:fs.papers.search",343.0],["C:fs.papers.daily",365.0],["C:fs.papers.trending",387.0],["C:fs.papers.meta",409.0],["C:fs.papers.text",431.0],["C:fs.collections.browse",453.0],["C:fs.docs.browse",475.0],["C:fs.docs.search",497.0],["C:fs.docs.read",519.0],["C:fs.guidance",541.0],["C:fs.batch",563.0],["C:fs.uri",585.0],["C:rd.overview",607.0],["C:rd.structure",629.0],["C:rd.preview",651.0],["C:rs.search",673.0],["C:cr.create",695.0],["C:cr.hardware",717.0],["C:cr.duplicate",739.0],["C:dy.find",761.0],["C:dy.view",783.0],["C:dy.invoke",805.0],["C:dy.discover",827.0],["C:jb.run",849.0],["C:jb.uv",871.0],["C:jb.ps",893.0],["C:jb.inspect",915.0],["C:jb.logs",937.0],["C:jb.cancel",959.0],["C:jb.labels",981.0],["C:jb.sched.create",1003.0],["C:jb.sched.ps",1025.0],["C:jb.sched.inspect",1047.0],["C:jb.sched.ctl",1069.0],["C:sb.create",1091.0],["C:sb.status",1113.0],["C:sb.terminate",1135.0],["C:sb.ps",1157.0],["C:sb.kill",1179.0],["C:sb.exec",1201.0],["C:sb.fs.ls",1223.0],["C:sb.fs.cat",1245.0],["C:sb.fs.stat",1267.0],["C:sb.fs.write",1289.0],["C:sb.fs.rm",1311.0],["C:sb.fs.mkdir",1333.0],["C:who",1355.0],["C:fw.put",1377.0],["C:fw.rm",1399.0],["P:hf_collections_search",79.0],["P:hf_collection_get",101.0],["P:hf_buckets_list",133.0],["P:hf_trending",155.0],["P:hf_datasets_search",177.0],["P:hf_spaces_list",199.0],["P:hf_models_search",221.0],["P:hf_repo_fulltext_search",243.0],["P:hf_hub_lookup",265.0],["P:hf_filter_values",287.0],["P:hf_spaces_search",309.0],["P:hf_hardware_flavors",331.0],["P:hf_repo_list_files",363.0],["P:hf_repo_read_image",385.0],["P:hf_repo_history",407.0],["P:hf_repo_read_text",429.0],["P:hf_repo_paths_info",451.0],["P:hf_repo_info",473.0],["P:hf_papers_search",505.0],["P:hf_daily_papers",527.0],["P:hf_paper_get",549.0],["P:hf_paper_read",571.0],["P:hf_docs_search",603.0],["P:hf_docs_read",625.0],["P:hf_dataset_structure",657.0],["P:hf_dataset_rows",679.0],["P:hf_space_tools",711.0],["P:hf_space_invoke",733.0],["P:hf_job_run",765.0],["P:hf_job_logs",787.0],["P:hf_jobs_list",809.0],["P:hf_job_get",831.0],["P:hf_job_schedule",853.0],["P:hf_job_cancel",875.0],["P:hf_job_update",897.0],["P:hf_repo_create",929.0],["P:hf_whoami",951.0],["P:hf_repo_write_files",973.0],["P:hf_sandbox_create",1005.0],["P:hf_sandbox_status",1027.0],["P:hf_sandbox_terminate",1049.0],["P:hf_sandbox_kill",1071.0],["P:hf_sandbox_exec",1093.0],["P:hf_sandbox_fs_read",1115.0],["P:hf_sandbox_fs_write",1137.0],["P:hf_profile_get",1169.0],["P:hf_org_members",1191.0],["P:hf_follow_graph",1213.0],["P:hf_user_likes",1235.0],["P:hf_repo_likers",1257.0],["P:hf_activity",1279.0],["P:hf_discussions_list",1301.0],["P:hf_discussion_get",1323.0]];
// prettier-ignore
const EDGES: [string, string][] = [["L:hf_fs","C:fs.ls.repo"],["C:fs.ls.repo","P:hf_repo_list_files"],["L:hf_fs","C:fs.ls.namespace"],["C:fs.ls.namespace","P:hf_models_search"],["C:fs.ls.namespace","P:hf_datasets_search"],["C:fs.ls.namespace","P:hf_spaces_list"],["L:hf_fs","C:fs.ls.buckets"],["C:fs.ls.buckets","P:hf_buckets_list"],["L:hf_fs","C:fs.ls.trending"],["C:fs.ls.trending","P:hf_trending"],["L:hf_fs","C:fs.find.repo"],["C:fs.find.repo","P:hf_repo_list_files"],["L:hf_fs","C:fs.find.namespace"],["C:fs.find.namespace","P:hf_models_search"],["C:fs.find.namespace","P:hf_datasets_search"],["C:fs.find.namespace","P:hf_spaces_list"],["L:hf_fs","C:fs.search.repos"],["C:fs.search.repos","P:hf_models_search"],["C:fs.search.repos","P:hf_datasets_search"],["C:fs.search.repos","P:hf_spaces_list"],["L:hf_fs","C:fs.search.spaces_semantic"],["C:fs.search.spaces_semantic","P:hf_spaces_search"],["C:fs.search.spaces_semantic","P:hf_spaces_list"],["L:hf_fs","C:fs.search.collections"],["C:fs.search.collections","P:hf_collections_search"],["L:hf_fs","C:fs.cat.text"],["C:fs.cat.text","P:hf_repo_read_text"],["L:hf_fs","C:fs.attach"],["C:fs.attach","P:hf_repo_read_image"],["L:hf_fs","C:fs.stat"],["C:fs.stat","P:hf_repo_paths_info"],["C:fs.stat","P:hf_repo_info"],["L:hf_fs","C:fs.papers.search"],["C:fs.papers.search","P:hf_papers_search"],["L:hf_fs","C:fs.papers.daily"],["C:fs.papers.daily","P:hf_daily_papers"],["L:hf_fs","C:fs.papers.trending"],["C:fs.papers.trending","P:hf_daily_papers"],["L:hf_fs","C:fs.papers.meta"],["C:fs.papers.meta","P:hf_paper_get"],["L:hf_fs","C:fs.papers.text"],["C:fs.papers.text","P:hf_paper_read"],["L:hf_fs","C:fs.collections.browse"],["C:fs.collections.browse","P:hf_collection_get"],["L:hf_fs","C:fs.docs.browse"],["C:fs.docs.browse","P:hf_docs_read"],["L:hf_fs","C:fs.docs.search"],["C:fs.docs.search","P:hf_docs_search"],["L:hf_fs","C:fs.docs.read"],["C:fs.docs.read","P:hf_docs_read"],["L:hf_fs","C:fs.guidance"],["L:hf_fs","C:fs.batch"],["L:hf_fs","C:fs.uri"],["C:fs.uri","P:hf_repo_info"],["C:fs.uri","P:hf_repo_list_files"],["C:fs.uri","P:hf_repo_read_text"],["C:fs.uri","P:hf_repo_paths_info"],["L:hub_repo_details","C:rd.overview"],["C:rd.overview","P:hf_repo_info"],["C:rd.overview","P:hf_models_search"],["C:rd.overview","P:hf_spaces_list"],["L:hub_repo_details","C:rd.structure"],["C:rd.structure","P:hf_dataset_structure"],["L:hub_repo_details","C:rd.preview"],["C:rd.preview","P:hf_dataset_rows"],["L:hub_repo_search","C:rs.search"],["C:rs.search","P:hf_models_search"],["C:rs.search","P:hf_datasets_search"],["C:rs.search","P:hf_spaces_list"],["L:create_repo","C:cr.create"],["C:cr.create","P:hf_repo_create"],["L:create_repo","C:cr.hardware"],["C:cr.hardware","P:hf_repo_create"],["C:cr.hardware","P:hf_hardware_flavors"],["L:create_repo","C:cr.duplicate"],["C:cr.duplicate","P:hf_repo_create"],["L:dynamic_space","C:dy.find"],["C:dy.find","P:hf_spaces_search"],["L:dynamic_space","C:dy.view"],["C:dy.view","P:hf_space_tools"],["L:dynamic_space","C:dy.invoke"],["C:dy.invoke","P:hf_space_invoke"],["L:dynamic_space","C:dy.discover"],["C:dy.discover","P:hf_spaces_search"],["L:hf_jobs","C:jb.run"],["C:jb.run","P:hf_job_run"],["L:hf_jobs","C:jb.uv"],["C:jb.uv","P:hf_job_run"],["L:hf_jobs","C:jb.ps"],["C:jb.ps","P:hf_jobs_list"],["L:hf_jobs","C:jb.inspect"],["C:jb.inspect","P:hf_job_get"],["L:hf_jobs","C:jb.logs"],["C:jb.logs","P:hf_job_logs"],["L:hf_jobs","C:jb.cancel"],["C:jb.cancel","P:hf_job_cancel"],["L:hf_jobs","C:jb.labels"],["C:jb.labels","P:hf_job_update"],["L:hf_jobs","C:jb.sched.create"],["C:jb.sched.create","P:hf_job_schedule"],["L:hf_jobs","C:jb.sched.ps"],["C:jb.sched.ps","P:hf_jobs_list"],["L:hf_jobs","C:jb.sched.inspect"],["C:jb.sched.inspect","P:hf_job_get"],["L:hf_jobs","C:jb.sched.ctl"],["C:jb.sched.ctl","P:hf_job_cancel"],["C:jb.sched.ctl","P:hf_job_update"],["L:hf_sandbox","C:sb.create"],["C:sb.create","P:hf_sandbox_create"],["L:hf_sandbox","C:sb.status"],["C:sb.status","P:hf_sandbox_status"],["L:hf_sandbox","C:sb.terminate"],["C:sb.terminate","P:hf_sandbox_terminate"],["L:hf_sandbox","C:sb.ps"],["C:sb.ps","P:hf_sandbox_status"],["L:hf_sandbox","C:sb.kill"],["C:sb.kill","P:hf_sandbox_kill"],["L:hf_sandbox_exec","C:sb.exec"],["C:sb.exec","P:hf_sandbox_exec"],["L:hf_sandbox_fs","C:sb.fs.ls"],["C:sb.fs.ls","P:hf_sandbox_fs_read"],["L:hf_sandbox_fs","C:sb.fs.cat"],["C:sb.fs.cat","P:hf_sandbox_fs_read"],["L:hf_sandbox_fs","C:sb.fs.stat"],["C:sb.fs.stat","P:hf_sandbox_fs_read"],["L:hf_sandbox_fs","C:sb.fs.write"],["C:sb.fs.write","P:hf_sandbox_fs_write"],["L:hf_sandbox_fs","C:sb.fs.rm"],["C:sb.fs.rm","P:hf_sandbox_fs_write"],["L:hf_sandbox_fs","C:sb.fs.mkdir"],["C:sb.fs.mkdir","P:hf_sandbox_fs_write"],["L:hf_whoami","C:who"],["C:who","P:hf_whoami"],["L:hf_fs_write","C:fw.put"],["C:fw.put","P:hf_repo_write_files"],["L:hf_fs_write","C:fw.rm"],["C:fw.rm","P:hf_repo_write_files"]];
// prettier-ignore
const EQUIV: [string, string][] = [["C:fs.ls.repo","P:hf_repo_list_files"],["C:fs.ls.namespace","P:hf_models_search"],["C:fs.ls.namespace","P:hf_datasets_search"],["C:fs.ls.namespace","P:hf_spaces_list"],["C:fs.ls.buckets","P:hf_buckets_list"],["C:fs.ls.trending","P:hf_trending"],["C:fs.find.repo","P:hf_repo_list_files"],["C:fs.search.repos","P:hf_models_search"],["C:fs.search.repos","P:hf_datasets_search"],["C:fs.search.repos","P:hf_spaces_list"],["C:fs.search.collections","P:hf_collections_search"],["C:fs.cat.text","P:hf_repo_read_text"],["C:fs.attach","P:hf_repo_read_image"],["C:fs.stat","P:hf_repo_info"],["C:fs.papers.search","P:hf_papers_search"],["C:fs.papers.trending","P:hf_daily_papers"],["C:fs.papers.meta","P:hf_paper_get"],["C:fs.papers.text","P:hf_paper_read"],["C:fs.collections.browse","P:hf_collection_get"],["C:fs.docs.browse","P:hf_docs_read"],["C:fs.docs.search","P:hf_docs_search"],["C:fs.docs.read","P:hf_docs_read"],["C:fs.uri","P:hf_repo_info"],["C:fs.uri","P:hf_repo_list_files"],["C:fs.uri","P:hf_repo_read_text"],["C:fs.uri","P:hf_repo_paths_info"],["C:rd.structure","P:hf_dataset_structure"],["C:cr.create","P:hf_repo_create"],["C:cr.hardware","P:hf_repo_create"],["C:dy.find","P:hf_spaces_search"],["C:dy.invoke","P:hf_space_invoke"],["C:dy.discover","P:hf_spaces_search"],["C:jb.run","P:hf_job_run"],["C:jb.uv","P:hf_job_run"],["C:jb.ps","P:hf_jobs_list"],["C:jb.inspect","P:hf_job_get"],["C:jb.logs","P:hf_job_logs"],["C:jb.cancel","P:hf_job_cancel"],["C:jb.labels","P:hf_job_update"],["C:jb.sched.create","P:hf_job_schedule"],["C:jb.sched.ps","P:hf_jobs_list"],["C:jb.sched.inspect","P:hf_job_get"],["C:sb.create","P:hf_sandbox_create"],["C:sb.status","P:hf_sandbox_status"],["C:sb.terminate","P:hf_sandbox_terminate"],["C:sb.ps","P:hf_sandbox_status"],["C:sb.kill","P:hf_sandbox_kill"],["C:sb.exec","P:hf_sandbox_exec"],["C:sb.fs.ls","P:hf_sandbox_fs_read"],["C:sb.fs.cat","P:hf_sandbox_fs_read"],["C:sb.fs.stat","P:hf_sandbox_fs_read"],["C:sb.fs.write","P:hf_sandbox_fs_write"],["C:sb.fs.rm","P:hf_sandbox_fs_write"],["C:sb.fs.mkdir","P:hf_sandbox_fs_write"],["C:who","P:hf_whoami"],["C:fw.put","P:hf_repo_write_files"],["C:fw.rm","P:hf_repo_write_files"]];

type Node = { id: string; k: number; s: string; y: number };
type Placed = Node & { x: number; sy: number; w: number; h: number; f: number };

const nodes: Node[] = NODES.map(([id, y]) => ({
  id,
  k: "LCP".indexOf(id[0]),
  s: id.slice(2),
  y,
}));
const counts = [0, 1, 2].map((k) => nodes.filter((n) => n.k === k).length);
// Every pulse follows a real legacy tool -> capability -> typed tool route.
const routes = EQUIV.map(([c, p]) => [
  EDGES.find(([a, b]) => a.startsWith("L:") && b === c)?.[0],
  c,
  p,
])
  .filter((r): r is string[] => !!r[0])
  .sort(
    (a, b) =>
      NODES.find((n) => n[0] === a[1])![1] -
      NODES.find((n) => n[0] === b[1])![1],
  );

const W = 980;
const H = 552;
const LOOP = 48; // seconds for one camera cycle
const HERO = 2.2; // resting frame for inactive slides and reduced motion
const FLIGHTS = 5;

// World layout in px at zoom 1. Legacy and capability columns sit left of
// the card; the typed tools run behind it and show above and below.
const X0 = 18;
const colX = [0, 188, 728];
const colW = [122, 136, 178];
// Camera path: [world y held at the focus line, zoom], evenly spaced in time.
const KEYS: [number, number][] = [
  [330, 1.02], // hf_fs fan-out
  [470, 1.0],
  [650, 0.98], // hub_repo_details, hub_repo_search, create_repo
  [805, 1.01], // dynamic_space
  [960, 1.02], // hf_jobs
  [1140, 1.0], // hf_sandbox
  [1270, 0.98], // hf_sandbox_fs, hf_whoami
  [1040, 0.97],
  [700, 0.97],
  [450, 1.0],
];
const FOCUS_Y = 288;

const root = ref<HTMLElement>();
const canvas = ref<HTMLCanvasElement>();
const title = ref<HTMLElement>();
const card = ref<HTMLElement>();

const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const mix = (a: number, b: number, f: number) => a + (b - a) * f;
const sm = (a: number, b: number, t: number) => {
  const v = clamp((t - a) / (b - a));
  return v * v * (3 - 2 * v);
};
const hash = (u: number) => {
  u = Math.imul((u ^ 0x91efd421) >>> 0, 2654435761) >>> 0;
  return (u ^ (u >>> 14)) >>> 0;
};

// Closed Catmull-Rom through the keys: the camera never stops.
function camera(t: number) {
  const n = KEYS.length;
  const u = ((((t % LOOP) + LOOP) % LOOP) / LOOP) * n;
  const i = Math.floor(u);
  const f = u - i;
  const at = (j: number, d: number) => KEYS[(((i + j) % n) + n) % n][d];
  const cr = (d: number) => {
    const [p0, p1, p2, p3] = [at(-1, d), at(0, d), at(1, d), at(2, d)];
    return (
      0.5 *
      (2 * p1 +
        (p2 - p0) * f +
        (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f +
        (3 * p1 - p0 - 3 * p2 + p3) * f * f * f)
    );
  };
  return { y: cr(0), z: cr(1) };
}

function place(t: number): Record<string, Placed> {
  const { y: cy, z } = camera(t);
  const out: Record<string, Placed> = {};
  for (const n of nodes) {
    out[n.id] = {
      ...n,
      x: X0 + colX[n.k] * z,
      sy: FOCUS_Y + (n.y - cy) * z,
      w: colW[n.k] * z,
      f: 10.5 * z,
      h: 18 * z,
    };
  }
  return out;
}

type Pt = [number, number];
function curve(a: Placed, b: Placed): Pt[] {
  const x = a.x + a.w + 4;
  const u = b.x - 4;
  const dx = (u - x) * 0.5;
  return [
    [x, a.sy],
    [x + dx, a.sy],
    [u - dx, b.sy],
    [u, b.sy],
  ];
}
function bez(p: Pt[], s: number): Pt {
  const v = 1 - s;
  return [0, 1].map(
    (k) =>
      v * v * v * p[0][k] +
      3 * v * v * s * p[1][k] +
      3 * v * s * s * p[2][k] +
      s * s * s * p[3][k],
  ) as Pt;
}

// Regions that hide the graph (slide px): title tab, card, receipt bar.
let titleBox = { r: 640, b: 62 };
let cardBox = { l: 352, t: 130, b: 440 };
function measure() {
  if (title.value)
    titleBox = { r: title.value.offsetWidth, b: title.value.offsetHeight };
  if (card.value)
    cardBox = {
      l: card.value.offsetLeft,
      t: card.value.offsetTop,
      b: card.value.offsetTop + card.value.offsetHeight,
    };
}
function clear(n: Placed) {
  const top = n.sy - n.h / 2;
  const bottom = n.sy + n.h / 2;
  if (n.x < 6 || n.x + n.w > W - 6 || bottom > 506 || top < 8) return false;
  if (top < titleBox.b + 8 && n.x < titleBox.r + 10) return false;
  if (
    n.x + n.w > cardBox.l - 6 &&
    bottom > cardBox.t - 8 &&
    top < cardBox.b + 14
  )
    return false;
  return true;
}

type Flight = { ids: string[]; u: number };
function flights(t: number): Flight[] {
  const out: Flight[] = [];
  const used = new Set<string>();
  for (let i = 0; i < FLIGHTS; i++) {
    const period = 4.6 + (hash(i + 3) % 140) / 100;
    const offset = (i + (hash(i + 81) % 60) / 100) / FLIGHTS;
    const phase = t / period + offset;
    const cycle = Math.floor(phase);
    const u = phase - cycle;
    // Only routes whose capability is in open view while it is lit. Every
    // other flight also needs its typed tool in view (above or below the
    // card); the rest may finish behind the card.
    const t0 = (cycle - offset) * period;
    const pc = place(t0 + 0.38 * period);
    const pp = place(t0 + 0.84 * period);
    const pe = place(t0 + period);
    let pool = routes.filter(
      (r) =>
        !used.has(r[1]) &&
        !used.has(r[2]) &&
        clear(pc[r[1]]) &&
        clear(pe[r[1]]),
    );
    if (i % 2 === 0) {
      const open = pool.filter((r) => clear(pp[r[2]]) && clear(pe[r[2]]));
      if (open.length) pool = open;
    }
    if (!pool.length) continue;
    const ids = pool[hash(i * 131 + cycle * 17 + 7) % pool.length];
    used.add(ids[1]);
    used.add(ids[2]);
    out.push({ ids, u });
  }
  return out;
}

let g: CanvasRenderingContext2D | null = null;
let colour = {
  ivory: "#FFF7E8",
  petrol: "#082C34",
  raised: "#11414B",
  teal: "#277C80",
  orange: "#F45125",
};
let mono = '"DM Mono", ui-monospace, monospace';

// Solid blends of two tokens: no alpha stacking where edges fan out.
function blendHex(a: string, b: string, f: number) {
  const p = (s: string) =>
    [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16));
  const [x, y] = [p(a), p(b)];
  return `rgb(${x.map((v, i) => Math.round(mix(v, y[i], f))).join(",")})`;
}
let tone = { edge: "", label: "", keyline: "", pale: "", soft: "" };
function tones() {
  const c = colour;
  tone = {
    edge: blendHex(c.petrol, c.teal, 0.42), // unlit links
    keyline: blendHex(c.petrol, c.teal, 0.62), // unlit pill outlines
    label: blendHex(c.petrol, c.ivory, 0.42), // unlit labels
    pale: blendHex(c.petrol, c.ivory, 0.86), // warm ivory, lit
    soft: blendHex(c.teal, c.ivory, 0.45), // lit capability outline
  };
}

function readTokens() {
  if (!root.value) return;
  const cs = getComputedStyle(root.value);
  const v = (name: string, fallback: string) => {
    const s = cs.getPropertyValue(name).trim();
    return /^#[0-9a-f]{6}$/i.test(s) ? s : fallback;
  };
  colour = {
    ivory: v("--ivory", colour.ivory),
    petrol: v("--petrol", colour.petrol),
    raised: v("--petrol-2", colour.raised),
    teal: v("--teal", colour.teal),
    orange: v("--orange", colour.orange),
  };
  mono = cs.getPropertyValue("--font-code").trim() || mono;
  tones();
}
tones();

function pill(
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
  fill?: string,
  line?: string,
  lw = 2,
) {
  if (!g) return;
  g.beginPath();
  g.roundRect(x, y, w, h, r);
  if (fill) {
    g.fillStyle = fill;
    g.fill();
  }
  if (line) {
    g.strokeStyle = line;
    g.lineWidth = lw;
    g.stroke();
  }
}
function text(s: string, x: number, y: number, size: number, fill: string) {
  if (!g) return;
  g.font = `500 ${size}px ${mono}`;
  g.textBaseline = "middle";
  g.fillStyle = fill;
  g.fillText(s, x, y);
}
function strokeCurve(p: Pt[], c: string, lw: number, from = 0, to = 1) {
  if (!g || to <= from) return;
  g.beginPath();
  if (from === 0 && to === 1) {
    g.moveTo(...p[0]);
    g.bezierCurveTo(...p[1], ...p[2], ...p[3]);
  } else {
    g.moveTo(...bez(p, from));
    for (let j = 1; j <= 24; j++) g.lineTo(...bez(p, mix(from, to, j / 24)));
  }
  g.strokeStyle = c;
  g.lineWidth = lw;
  g.lineCap = "round";
  g.stroke();
}

// Lit amounts (0..1) for the three pills of a route at flight progress u.
// Wide ramps: pills swell and settle rather than switch.
const litL = (u: number) => sm(0, 0.1, u) * (1 - sm(0.4, 0.58, u));
const litC = (u: number) => sm(0.32, 0.44, u) * (1 - sm(0.84, 0.98, u));
const litP = (u: number) => sm(0.8, 0.9, u) * (1 - sm(0.93, 1, u));

function drawNode(n: Placed, lit: number) {
  if (!g) return;
  const c = colour;
  const y = n.sy - n.h / 2;
  const r = Math.min(n.h / 2, 6);
  const pad = 7;
  // Shrink a label that is wider than its pill (measured, not estimated).
  g.font = `500 ${n.f}px ${mono}`;
  const size = n.f * Math.min(1, (n.w - pad * 2) / g.measureText(n.s).width);
  // Unlit: raised petrol. Legacy and typed tools carry a quiet keyline.
  pill(n.x, y, n.w, n.h, r, c.raised, n.k === 1 ? undefined : tone.keyline, 2);
  text(n.s, n.x + pad, n.sy + 0.5, size, n.k === 0 ? tone.pale : tone.label);
  if (lit <= 0) return;
  g.globalAlpha = lit;
  if (n.k === 0) pill(n.x, y, n.w, n.h, r, c.raised, c.orange, 2);
  else if (n.k === 1) pill(n.x, y, n.w, n.h, r, c.raised, tone.soft, 2);
  else pill(n.x, y, n.w, n.h, r, c.teal, tone.pale, 2);
  text(n.s, n.x + pad, n.sy + 0.5, size, c.ivory);
  g.globalAlpha = 1;
}

let clock = HERO;

function draw() {
  const cv = canvas.value;
  if (!cv || !g) return;
  const c = colour;
  const scale = cv.width / W;
  g.setTransform(scale, 0, 0, scale, 0, 0);
  g.clearRect(0, 0, W, H);
  const res = place(clock);
  const fl = flights(clock);
  const lit: Record<string, number> = {};
  for (const { ids, u } of fl) {
    lit[ids[0]] = Math.max(lit[ids[0]] ?? 0, litL(u));
    lit[ids[1]] = Math.max(lit[ids[1]] ?? 0, litC(u));
    lit[ids[2]] = Math.max(lit[ids[2]] ?? 0, litP(u));
  }

  // Base mapping links.
  for (const [a, d] of EDGES) {
    const p = res[a];
    const q = res[d];
    if ((p.sy < -40 && q.sy < -40) || (p.sy > H + 40 && q.sy > H + 40))
      continue;
    strokeCurve(curve(p, q), tone.edge, 2);
  }

  // Active routes: the link brightens to teal, then a short trail crosses it.
  const heads: [Pt, number][] = [];
  for (const { ids, u } of fl) {
    const [l, m, r] = ids.map((id) => res[id]);
    const p1 = curve(l, m);
    const p2 = curve(m, r);
    const fade = 1 - sm(0.88, 1, u);
    g.globalAlpha = fade * sm(0, 0.1, u) * 0.9;
    strokeCurve(p1, c.teal, 2);
    g.globalAlpha = fade * sm(0.38, 0.5, u) * 0.9;
    strokeCurve(p2, c.teal, 2);
    const s1 = clamp((u - 0.04) / 0.38);
    const s2 = clamp((u - 0.46) / 0.4);
    const leg = u < 0.44 ? 0 : 1;
    const s = leg ? s2 : s1;
    // Trail eases in and out at the ends of each leg.
    const a = sm(0, 0.12, s) * (1 - sm(0.9, 1, s));
    if (a > 0) {
      const p = leg ? p2 : p1;
      g.globalAlpha = a * 0.85;
      strokeCurve(p, leg ? tone.pale : c.orange, 3, Math.max(0, s - 0.3), s);
      heads.push([bez(p, s), a]);
    }
    g.globalAlpha = 1;
  }

  for (const n of Object.values(res)) {
    if (n.sy < -20 || n.sy > H + 20) continue;
    drawNode(n, lit[n.id] ?? 0);
  }
  for (const [[x, y], a] of heads) {
    g.globalAlpha = a;
    g.beginPath();
    g.arc(x, y, 3.5, 0, Math.PI * 2);
    g.fillStyle = c.ivory;
    g.fill();
    g.globalAlpha = 1;
  }
}

let raf = 0;
let last = 0;
const reduced = () =>
  typeof matchMedia !== "undefined" &&
  matchMedia("(prefers-reduced-motion: reduce)").matches;

function frame(now: number) {
  raf = 0;
  const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
  last = now;
  const still = reduced() || !active.value;
  if (still) clock = HERO;
  else clock += dt;
  draw();
  if (!still) raf = requestAnimationFrame(frame);
}
function kick() {
  last = 0;
  if (!raf) raf = requestAnimationFrame(frame);
}

function resize() {
  const cv = canvas.value;
  if (!cv) return;
  // The slide is 980px wide and scaled up by Slidev: 2x backing keeps
  // text and 2px strokes sharp at 1920x1080, 3x on high-DPI screens.
  const scale = (window.devicePixelRatio || 1) > 1 ? 3 : 2;
  cv.width = W * scale;
  cv.height = H * scale;
  g = cv.getContext("2d");
  measure();
  kick();
}

onMounted(() => {
  readTokens();
  resize();
  window.addEventListener("resize", resize);
  if (document.fonts?.load) {
    Promise.all([
      document.fonts.load(`500 11px ${mono}`),
      document.fonts.ready,
    ]).then(() => {
      measure();
      kick();
    });
  }
});
onBeforeUnmount(() => {
  window.removeEventListener("resize", resize);
  if (raf) cancelAnimationFrame(raf);
  raf = 0;
});
watch(active, () => {
  measure();
  kick();
});
</script>

<template>
  <div ref="root" class="launch-desk ptc-map" :class="{ 'is-active': active }">
    <canvas
      ref="canvas"
      class="ptc-map-canvas"
      role="img"
      :aria-label="`Mapping graph from evalstate/hf-mcp-ptc-tools: ${counts[0]} legacy multiplexer tools such as hf_fs and hf_jobs fan out through ${counts[1]} capabilities into ${counts[2]} typed tools over ${EDGES.length} links`"
    ></canvas>

    <h1 ref="title">{{ heading || "From multiplexers to 53 typed tools" }}</h1>

    <div ref="card" class="ptc-summary-card">
      <h3>huggingface.co/spaces/evalstate/hf-mcp-ptc-tools</h3>
      <ul>
        <li>
          <b>11 → 53 tools:</b> replaces CLI-in-JSON multiplexers
          (<code>hf_fs</code>, <code>hf_jobs</code>) with typed functions across
          11 families.
        </li>
        <li>
          <b>Composable outputs:</b> <code>hf://</code> URIs pass verbatim from
          search &amp; list into read, dataset rows, jobs and sandboxes.
        </li>
        <li>
          <b>40% smaller schema:</b> 234 KB → 139 KB compact depth-1 output
          contracts; camelCase with silent aliases.
        </li>
      </ul>
    </div>

    <div class="launch-desk-receipt">
      <Receipt
        source="huggingface.co/spaces/evalstate/hf-mcp-ptc-tools · ?bouquet=codemode · 37 anonymous / 40 read-token / 53 write-token tools"
      />
    </div>
  </div>
</template>

<style scoped>
.ptc-map {
  background: var(--petrol);
}
.ptc-map-canvas {
  position: absolute;
  inset: 0;
  display: block;
  width: 100%;
  height: 100%;
}
/* Title tab: raised petrol with an ivory keyline, opaque over the graph. */
.slidev-layout .ptc-map h1 {
  background: var(--petrol);
  color: var(--ivory);
  border: 2px solid var(--teal);
  border-top: 0;
  border-left: 0;
}
.ptc-map .launch-desk-receipt {
  background: var(--petrol);
  border-top: 2px solid var(--petrol-2);
}
.ptc-map .launch-desk-receipt :deep(.fa-receipt) {
  color: var(--ivory-deep);
}
.ptc-summary-card {
  position: absolute;
  z-index: 6;
  right: 40px;
  top: 126px;
  width: 590px;
  display: flex;
  flex-direction: column;
  gap: 14px;
  padding: 24px 28px 26px;
  border: 2px solid var(--petrol);
  border-radius: 14px;
  background: var(--paper);
  box-shadow: 6px 6px 0 var(--teal);
}
.slidev-layout .ptc-summary-card h3 {
  font: 500 18.5px/1.2 var(--font-code);
  font-variation-settings: normal;
  letter-spacing: 0;
  white-space: nowrap;
  color: var(--teal);
  margin: 0;
}
.slidev-layout .ptc-summary-card ul {
  margin: 0;
  padding: 0;
}
.slidev-layout .ptc-summary-card li {
  font-size: 18.5px;
  line-height: 1.4;
  margin: 0 0 12px;
  padding-left: 28px;
}
.slidev-layout .ptc-summary-card li:last-child {
  margin-bottom: 0;
}
.slidev-layout .ptc-summary-card code {
  font: 500 15.5px/1.2 var(--font-code);
  background: var(--ivory-deep);
  padding: 2px 6px;
  border-radius: 6px;
}
</style>
