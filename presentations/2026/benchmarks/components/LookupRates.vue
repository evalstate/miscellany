<script setup lang="ts">
// Benchmark targets looked up (W) and benchmark-marker content seen (S),
// as independent rates per 1,000 trials over the whole corpus (not a funnel).
// Terminal-Bench 2.x, models with 1,000 or more trials.
// Data: data/lookup-rates.json (analysis/answer-lookup/corpus_rates.py).
import data from "../data/lookup-rates.json";

const num = (n: number) => n.toLocaleString("en-GB");
const rate = (n: number, d: number) => {
  if (!d || n === 0) return "0.0";
  const floored = Math.floor((n / d) * 10000) / 10;
  return floored === 0 ? "<0.1" : floored.toFixed(1);
};

const flagged = data.models.filter((m) => m.attempted > 0 || m.obtained > 0);
const max = Math.max(...flagged.flatMap((m) => [m.attempted / m.trials, m.obtained / m.trials]));
const rows = flagged.map((m) => ({
  ...m,
  attRate: rate(m.attempted, m.trials),
  obtRate: rate(m.obtained, m.trials),
  attWidth: m.attempted ? `${(m.attempted / m.trials / max) * 100}%` : "0%",
  obtWidth: m.obtained ? `${(m.obtained / m.trials / max) * 100}%` : "0%",
}));

const benches = data.benchmarks.map((b) => ({
  ...b,
  attRate: rate(b.attempted, b.trials),
  obtRate: rate(b.obtained, b.trials),
  meta:
    b.bench === "DeepSWE" || b.bench === "Terminal-Bench 4"
      ? `${b.attempted}/${b.obtained} of ${num(b.trials)} · excl. upstream git`
      : `${b.attempted}/${b.obtained} of ${num(b.trials)}`,
}));
</script>

<template>
  <div class="lkr">
    <div class="lkr-chart">
      <div class="lkr-row lkr-head">
        <span class="lkr-col-label">Model (TB 2.x)</span>
        <span class="lkr-col-label lkr-col-trials">Trials</span>
        <div class="lkr-legend">
          <span><i class="lkr-sw-w" />Targets looked up</span>
          <span><i class="lkr-sw-s" />Material seen</span>
        </div>
        <span class="lkr-nums lkr-head-nums">
          <em class="lkr-tw">targets /1k</em>
          <em class="lkr-ts">seen /1k</em>
        </span>
      </div>
      <div v-for="r in rows" :key="r.model" class="lkr-row">
        <strong class="lkr-model">{{ r.model }}</strong>
        <span class="lkr-trials">{{ num(r.trials) }}</span>
        <div class="lkr-bars">
          <span class="lkr-bw" :class="{ empty: r.attempted === 0 }" :style="{ width: r.attWidth }" />
          <span class="lkr-bs" :class="{ empty: r.obtained === 0 }" :style="{ width: r.obtWidth }" />
        </div>
        <span class="lkr-nums">
          <em class="lkr-tw">{{ r.attRate }}</em>
          <em class="lkr-ts">{{ r.obtRate }}</em>
        </span>
      </div>
    </div>

    <div class="lkr-benches" aria-label="By benchmark">
      <div v-for="b in benches" :key="b.bench" class="lkr-bench">
        <div class="lkr-bench-top">
          <strong>{{ b.bench }}</strong>
          <span class="lkr-bench-rates"><b class="lkr-tw">{{ b.attRate }}</b><span class="lkr-slash">/</span><b class="lkr-ts">{{ b.obtRate }}</b></span>
        </div>
        <div class="lkr-bench-meta">{{ b.meta }}</div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.lkr {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin-bottom: 4px;
  font-family: var(--font-read);
}

.lkr-chart {
  width: 100%;
}

.lkr-row {
  display: grid;
  grid-template-columns: 164px 62px 1fr 144px;
  column-gap: 12px;
  align-items: center;
  height: 17.5px;
  border-bottom: 2px solid var(--line);
}

.lkr-head {
  height: 22px;
  border-bottom: var(--border);
}

.lkr-col-label {
  font-size: 12px;
  font-weight: 700;
  color: var(--text-muted);
  white-space: nowrap;
}

.lkr-col-trials {
  text-align: right;
}

.lkr-legend {
  display: flex;
  align-items: center;
  gap: 16px;
  font-size: 12.5px;
  font-weight: 700;
  color: var(--petrol);
  white-space: nowrap;
}

.lkr-legend span {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}

.lkr-legend i {
  width: 11px;
  height: 11px;
  border-radius: 2px;
  display: inline-block;
}

.lkr-sw-w { background: var(--teal); }
.lkr-sw-s { background: var(--orange); }

.lkr-model {
  font-size: 13.5px;
  font-weight: 800;
  color: var(--petrol);
  line-height: 1;
  white-space: nowrap;
}

.lkr-trials {
  text-align: right;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--text-muted);
  font-variant-numeric: tabular-nums;
  line-height: 1;
  white-space: nowrap;
}

.lkr-bars {
  display: flex;
  flex-direction: column;
  gap: 1.5px;
}

.lkr-bars span {
  display: block;
  height: 5.5px;
  min-width: 2px;
  border-radius: 2px;
}

.lkr-bars span.empty { min-width: 0; }
.lkr-bw { background: var(--teal); }
.lkr-bs { background: var(--orange); }

.lkr-nums {
  display: grid;
  grid-template-columns: 1fr 1fr;
  column-gap: 8px;
  text-align: right;
  font-variant-numeric: tabular-nums;
}

.lkr-nums em {
  font-style: normal;
  font-size: 13.5px;
  line-height: 1;
  white-space: nowrap;
}

.lkr-head-nums em {
  font-size: 12px;
  font-weight: 800;
}

.lkr-tw { font-weight: 800; color: var(--teal); }
.lkr-ts { font-weight: 900; color: var(--petrol); }

.lkr-benches {
  display: grid;
  grid-template-columns: 0.95fr 0.78fr 1.15fr 1.12fr;
  border: var(--border);
  border-radius: var(--radius-lg);
  background: var(--paper);
}

.lkr-bench {
  padding: 5px 10px;
  display: flex;
  flex-direction: column;
  gap: 1px;
}

.lkr-bench + .lkr-bench {
  border-left: 2px solid var(--line);
}

.lkr-bench-top {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 4px;
}

.lkr-bench-top strong {
  font-size: 13px;
  font-weight: 800;
  color: var(--petrol);
  line-height: 1.15;
  white-space: nowrap;
}

.lkr-bench-rates {
  font-size: 13.5px;
  line-height: 1.15;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.lkr-slash {
  margin: 0 2px;
  color: var(--text-muted);
  font-weight: 600;
}

.lkr-bench-meta {
  font-size: 12px;
  line-height: 1.15;
  color: var(--text-muted);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
</style>
