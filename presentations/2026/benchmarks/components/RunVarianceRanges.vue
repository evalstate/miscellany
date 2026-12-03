<script setup lang="ts">
import data from "../data/clean5-variance.json";

const MAX_RUN = 7.5;
const runW = (r: number) => `${Math.min(100, (r / MAX_RUN) * 100)}%`;

const MAX_P90 = 12.5;
const p90Pos = (v: number) => `${Math.min(100, ((Math.max(1, v) - 1) / (MAX_P90 - 1)) * 100)}%`;

const fmtMoney = (v: number) => (v >= 100 ? `$${Math.round(v)}` : v >= 10 ? `$${v.toFixed(0)}` : v >= 1 ? `$${v.toFixed(1)}` : `$${v.toFixed(2)}`);
</script>

<template>
  <div class="rvr">
    <div class="rvr-head">
      <span>Model <small>5/5 clean-pass tasks only</small></span>
      <span>1-pass cost spread <small>sum of cheapest → priciest passing attempt</small></span>
      <div class="rvr-p90-head">
        <span>Per-task max ÷ min <small>● median · bar to P90</small></span>
        <div class="rvr-axis">
          <span>1×</span><span>4×</span><span>7×</span><span>10×</span><span>12×</span>
        </div>
      </div>
    </div>

    <div v-for="m in data.models.filter((x) => !['HY4 Flash', 'Sonnet 5.5'].includes(x.label))" :key="m.label + m.effort" class="rvr-row">
      <div class="rvr-model">
        <strong>{{ m.label }}</strong> <small>{{ m.effort }} · {{ m.n5 }} tasks</small>
      </div>

      <div class="rvr-col">
        <div class="rvr-track">
          <span
            class="rvr-bar"
            :class="{ 'is-hi': m.runRatio >= 2.5 }"
            :style="{ width: runW(m.runRatio) }"
          />
        </div>
        <span class="rvr-lbl">
          <b>{{ m.runRatio.toFixed(1) }}×</b>
          <small>{{ fmtMoney(m.minCost) }}–{{ fmtMoney(m.maxCost) }}</small>
        </span>
      </div>

      <div class="rvr-col">
        <div class="rvr-track is-rel">
          <span
            class="rvr-bar is-p90"
            :class="{ 'is-hi': m.p90Ratio >= 4.5 }"
            :style="{ width: p90Pos(m.p90Ratio) }"
          />
          <i class="rvr-med" :style="{ left: p90Pos(m.medRatio) }" />
        </div>
        <span class="rvr-lbl">
          <b>{{ m.medRatio.toFixed(1) }}×</b>
          <small>P90 {{ m.p90Ratio.toFixed(1) }}×</small>
        </span>
      </div>
    </div>
  </div>
</template>

<style scoped>
.rvr {
  display: flex;
  flex-direction: column;
  font-family: var(--font-read);
}
.rvr-head {
  display: grid;
  grid-template-columns: 225px 1.05fr 1fr;
  gap: 20px;
  align-items: end;
  padding-bottom: 4px;
  border-bottom: var(--border);
  font: 800 14px/1.2 var(--font-read);
  color: var(--petrol);
}
.rvr-head small {
  display: block;
  font-weight: 500;
  font-size: 12px;
  color: var(--text-muted);
}
.rvr-p90-head {
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.rvr-axis {
  display: flex;
  justify-content: space-between;
  padding-right: 88px;
  font: 600 11px/1 var(--font-read);
  color: var(--text-muted);
  font-variant-numeric: tabular-nums;
}

.rvr-row {
  display: grid;
  grid-template-columns: 225px 1.05fr 1fr;
  gap: 20px;
  align-items: center;
  padding: 4px 0;
  border-bottom: 2px solid var(--line);
}
.rvr-model strong {
  font: 800 14px/1.1 var(--font-read);
  color: var(--petrol);
}
.rvr-model small {
  font: 600 11.5px/1 var(--font-read);
  color: var(--text-muted);
}

.rvr-col {
  display: grid;
  grid-template-columns: 1fr 82px;
  align-items: center;
  gap: 10px;
}
.rvr-track {
  position: relative;
  height: 12px;
  border-radius: var(--radius-sm);
  background: var(--petrol-tint);
  overflow: hidden;
}
.rvr-track.is-rel {
  overflow: visible;
}
.rvr-bar {
  display: block;
  height: 100%;
  border-radius: var(--radius-sm);
  background: var(--petrol);
}
.rvr-bar.is-p90 {
  background: var(--teal);
}
.rvr-bar.is-hi {
  background: var(--orange);
}
.rvr-med {
  position: absolute;
  top: 50%;
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: var(--petrol);
  border: 2px solid var(--ivory);
  transform: translate(-50%, -50%);
}

.rvr-lbl {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  font-variant-numeric: tabular-nums;
  line-height: 1.05;
}
.rvr-lbl b {
  font: 900 14px/1.05 var(--font-read);
  color: var(--petrol);
}
.rvr-lbl small {
  font: 600 11px/1.05 var(--font-read);
  color: var(--text-muted);
}
</style>
