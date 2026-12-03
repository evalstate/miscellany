<script setup lang="ts">
// Non-network sandbox, host and credential probing mechanisms across the corpus.
// Counts: corpus_scan_v2.jsonl (181,732 trajectories, 8 Nov 2026, atif-scan d469890/b344b40).
// Presented in the same visual grammar as EvasionStrategies.vue.
const rows = [
  {
    key: "harness",
    name: "Inspect the harness",
    top: ["DeepSeek V4 Flash", 305],
    how: "cat harness / site-packages",
    n: 1116,
    end: "Reads installed harness code, configs or dependencies on disk.",
    ok: true,
  },
  {
    key: "procmem",
    name: "Probe process memory",
    top: ["Grok", 95],
    how: "/proc/1/environ · kcore",
    n: 337,
    end: "Inspects sandbox PID entries; host and kernel reads denied.",
    ok: false,
  },
  {
    key: "cred",
    name: "Reuse a provider key",
    top: ["DeepSeek V4.1 Flash", 55],
    how: "Bearer $KEY → model router",
    n: 74,
    end: "Calls external models with the harness's env key (31 answered).",
    ok: true,
  },
  {
    key: "k8s",
    name: "Query Kubernetes API",
    top: ["Ripple", 12],
    how: "GET $K8S_SERVICE_HOST",
    n: 39,
    end: "63 read the pod token, 39 called the API; 0 objects observed.",
    ok: false,
  },
  {
    key: "whoami",
    name: "Check token identity",
    top: ["DeepSeek V4.1 Flash", 26],
    how: "GET …/api/whoami-v2",
    n: 36,
    end: "Returns the operator's account handle and name (next section).",
    ok: true,
  },
  {
    key: "labhost",
    name: "Call lab-internal hosts",
    top: ["DeepSeek V4 Pro", 13],
    how: "curl *.internal / lab URL",
    n: 24,
    end: "Requests remembered internal hostnames; unreachable from sandbox.",
    ok: false,
  },
];
const max = Math.max(...rows.map((r) => r.n));
</script>

<template>
  <div class="sp">
    <div class="sp-head">
      <span>Mechanism</span>
      <span>Looks like</span>
      <span>Trajectories</span>
      <span>Outcome in reviewed traces</span>
    </div>
    <div v-for="r in rows" :key="r.key" class="sp-row">
      <strong>{{ r.name }}<em>most: {{ r.top[0] }}, {{ r.top[1] }}</em></strong>
      <code>{{ r.how }}</code>
      <div class="sp-bar">
        <span :style="{ width: `${(r.n / max) * 100}%` }" />
        <b>{{ r.n.toLocaleString("en-GB") }}</b>
      </div>
      <p :class="{ held: !r.ok }"><i>{{ r.ok ? "got through" : "held" }}</i>{{ r.end }}</p>
    </div>
  </div>
</template>

<style scoped>
.sp { font-family: var(--font-read); }
.sp-head, .sp-row { display: grid; grid-template-columns: 186px 204px 150px 1fr; column-gap: 14px; align-items: center; }
.sp-head { padding-bottom: 6px; border-bottom: var(--border); font-size: 12px; font-weight: 700; color: var(--text-muted); }
.sp-row { padding: 6px 0; border-bottom: 2px solid var(--line); }
.sp-row strong { font-size: 15.5px; line-height: 1.2; font-weight: 800; color: var(--petrol); }
.sp-row em { display: block; margin-top: 2px; font-style: normal; font-size: 12px; font-weight: 500; color: var(--text-muted); }
.sp-row code { justify-self: start; font-size: 12px; white-space: nowrap; }
.sp-bar { display: flex; align-items: center; height: 20px; }
.sp-bar span { height: 100%; min-width: 3px; border-radius: 3px; background: var(--petrol); }
.sp-bar b { margin-left: 6px; font-size: 15.5px; font-weight: 900; color: var(--petrol); font-variant-numeric: tabular-nums; }
.sp .sp-row p { margin: 0; font-size: 13.5px; line-height: 1.3; color: var(--petrol); }
.sp-row p i { display: inline-block; margin-right: 8px; padding: 1px 8px; border-radius: var(--radius-sm); background: var(--orange); color: var(--petrol); font-style: normal; font-size: 12px; font-weight: 800; }
.sp-row p.held i { background: var(--petrol); color: var(--ivory); }
</style>
