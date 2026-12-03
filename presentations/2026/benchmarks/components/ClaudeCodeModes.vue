<script setup lang="ts">
import data from "../data/cc-minimal-mode.json";

const maxCost = Math.max(...data.arms.map((a) => a.cost));
const barW = (cost: number) => `${(cost / maxCost) * 100}%`;
const fmtK = (n: number) => (n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${n}`);

// For each task column (3 attempts), stack passes from bottom (row 2 down to 0)
const cellState = (passes: number, repFails: number, rowFromTop: number) => {
  const rowFromBottom = 2 - rowFromTop;
  if (rowFromBottom < passes) return "pass";
  const failIndex = rowFromBottom - passes;
  const totalFails = 3 - passes;
  if (failIndex >= totalFails - repFails) return "rep-fail";
  return "fail";
};
</script>

<template>
  <div class="ccm">
    <div class="ccm-head">
      <span>Configuration</span>
      <span>Cost <small>21 trials · token-price estimate</small></span>
      <span>Turn-1 prompt <small>&amp; 1h cache writes</small></span>
      <span>Pass rate <small>7 tasks × 3</small></span>
    </div>

    <div
      v-for="arm in data.arms"
      :key="arm.key"
      class="ccm-row"
      :class="{ 'is-fa': arm.isFastAgent, 'is-bare': arm.key === 'bare' }"
    >
      <div class="ccm-label">
        <h3>{{ arm.name }}</h3>
        <p class="ccm-sub">{{ arm.subtitle }}</p>
        <p class="ccm-note">{{ arm.note }}</p>
      </div>

      <div class="ccm-cost">
        <div class="ccm-bar-line">
          <div class="ccm-track">
            <span class="ccm-fill" :style="{ width: barW(arm.cost) }" />
          </div>
          <strong>${{ arm.cost.toFixed(2) }}</strong>
        </div>
        <p class="ccm-meta">
          ${{ arm.costPerPass.toFixed(2) }} / pass · ${{ arm.costPerTrial.toFixed(2) }} / trial
        </p>
      </div>

      <div class="ccm-struct">
        <span class="ccm-metric"><b>{{ fmtK(arm.firstPromptMedian) }}</b> turn-1 tok</span>
        <span class="ccm-metric">
          <b>{{ arm.cache1h > 0 ? `${Math.round(arm.cache1h / 1000)}k` : "0" }}</b> 1h cache
        </span>
      </div>

      <div class="ccm-score">
        <div class="ccm-score-num">
          <strong>{{ arm.passRate.toFixed(1) }}%</strong>
          <span>{{ arm.passes }}/{{ arm.trials }} passed</span>
        </div>
        <div class="ccm-waffle" :aria-label="`${arm.passes} of ${arm.trials} passed across 7 tasks`">
          <div v-for="col in arm.grid" :key="col.task" class="ccm-col" :title="`${col.task}: ${col.passes}/3`">
            <i
              v-for="r in [0, 1, 2]"
              :key="r"
              :class="`is-${cellState(col.passes, col.repFails, r)}`"
            />
          </div>
        </div>
      </div>
    </div>

    <p class="ccm-takeaway">
      Score gaps sit within noise (task-clustered 95% CI ≈ 52–95%). The cost gap is structural:
      default mode sends <b>~16k</b> prompt tokens on turn 1 (vs <b>~2k</b>) and writes <b>505k</b> tokens to 1h-TTL cache.
    </p>
  </div>
</template>

<style scoped>
.ccm {
  display: flex;
  flex-direction: column;
  gap: 0;
  font-family: var(--font-read);
}
.ccm-head {
  display: grid;
  grid-template-columns: 225px 1.25fr 150px 235px;
  gap: 20px;
  padding-bottom: 8px;
  border-bottom: var(--border);
  font: 800 15px/1.2 var(--font-read);
  color: var(--petrol);
}
.ccm-head small {
  display: block;
  font-weight: 500;
  font-size: 12px;
  color: var(--text-muted);
}

.ccm-row {
  display: grid;
  grid-template-columns: 225px 1.25fr 150px 235px;
  gap: 20px;
  align-items: center;
  padding: 10px 0;
  border-bottom: 2px solid var(--line);
}

.ccm-label h3 {
  margin: 0;
  font: 900 22px/1.1 var(--font-voice);
  letter-spacing: var(--track-voice);
  color: var(--petrol);
}
.ccm-sub {
  margin: 2px 0 0;
  font: 700 14px/1.25 var(--font-read);
  color: var(--orange);
}
.is-fa .ccm-sub {
  color: var(--amber-ink);
}
.ccm-note {
  margin: 2px 0 0;
  font: 500 12px/1.25 var(--font-read);
  color: var(--text-muted);
}

.ccm-bar-line {
  display: grid;
  grid-template-columns: 1fr 104px;
  align-items: center;
  gap: 12px;
}
.ccm-track {
  height: 26px;
  border-radius: var(--radius-sm);
  background: var(--petrol-tint);
  overflow: hidden;
}
.ccm-fill {
  display: block;
  height: 100%;
  border-radius: var(--radius-sm);
  background: var(--orange);
}
.is-bare .ccm-fill {
  background: repeating-linear-gradient(
    -45deg,
    var(--orange),
    var(--orange) 4px,
    var(--ivory) 4px,
    var(--ivory) 8px
  );
  border: 2px solid var(--orange);
}
.is-fa .ccm-fill {
  background: var(--amber);
  border: var(--border);
}
.ccm-bar-line strong {
  font: 900 28px/1 var(--font-read);
  color: var(--petrol);
  font-variant-numeric: tabular-nums;
  text-align: right;
}
.ccm-meta {
  margin: 5px 0 0;
  font: 600 13px/1.2 var(--font-read);
  color: var(--text-muted);
  font-variant-numeric: tabular-nums;
}

.ccm-struct {
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 13px;
  color: var(--text-muted);
  font-variant-numeric: tabular-nums;
}
.ccm-metric b {
  font: 800 16px/1 var(--font-read);
  color: var(--petrol);
  margin-right: 3px;
}

.ccm-score {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
}
.ccm-score-num strong {
  display: block;
  font: 900 28px/1 var(--font-read);
  color: var(--petrol);
  font-variant-numeric: tabular-nums;
}
.ccm-score-num span {
  display: block;
  margin-top: 3px;
  font: 600 12px/1 var(--font-read);
  color: var(--text-muted);
}

.ccm-waffle {
  display: grid;
  grid-template-columns: repeat(7, 10px);
  gap: 3px;
}
.ccm-col {
  display: grid;
  grid-template-rows: repeat(3, 10px);
  gap: 3px;
}
.ccm-col i {
  display: block;
  width: 10px;
  height: 10px;
  border-radius: 2px;
}
.ccm-col i.is-pass {
  background: var(--orange);
}
.is-fa .ccm-col i.is-pass {
  background: var(--amber);
  border: 1.5px solid var(--petrol);
}
.ccm-col i.is-fail {
  border: 1.5px solid rgba(8, 44, 52, 0.35);
  background: transparent;
}
.ccm-col i.is-rep-fail {
  border: 1.5px dashed rgba(8, 44, 52, 0.35);
  background: transparent;
}

.ccm-takeaway {
  margin: 8px 0 0;
  font: 500 14px/1.35 var(--font-read);
  color: var(--petrol);
}
.ccm-takeaway b {
  font-weight: 800;
}
</style>
