<script setup lang="ts">
import data from "../data/harness-search-opt.json";
</script>

<template>
  <div class="hsc-grid">
    <!-- Left panel: Cross-harness & small-model cliff -->
    <section class="hsc-card">
      <div class="hsc-head">
        <h3>Smaller models skip tool search</h3>
        <p>First-step HF tool shown · 316 prompts · 124-tool mix</p>
      </div>

      <div class="hsc-groups">
        <div v-for="h in data.harnesses" :key="h.name" class="hsc-group">
          <div class="hsc-gtitle">
            <strong>{{ h.name }}</strong>
            <span>{{ h.mechanism }}</span>
          </div>

          <div class="hsc-bars">
            <div v-for="b in h.bars" :key="b.tier" class="hsc-bar-row">
              <span class="hsc-tier">{{ b.tier }}</span>
              <div class="hsc-track">
                <span
                  class="hsc-fill"
                  :class="`is-${b.tone}`"
                  :style="{ width: `${b.shown}%` }"
                />
              </div>
              <strong class="hsc-val" :class="{ 'is-warn-txt': b.tone === 'warn' }">
                {{ b.shown }}%
              </strong>
              <span v-if="b.webFirst >= 50" class="hsc-web-flag">
                {{ b.webFirst }}% web-1st
              </span>
              <span v-else class="hsc-web-pad" />
            </div>
          </div>
        </div>
      </div>

      <p class="hsc-foot">
        Codex Terra &amp; Luna jumped to <b>web search first</b> before reading <code>ALL_TOOLS</code>.
      </p>
    </section>

    <!-- Right panel: Codex upstream fixes + our SEO pass -->
    <section class="hsc-card">
      <div class="hsc-head">
        <h3>Codex fixes &amp; our SEO pass</h3>
        <p>Before → after exposure (grey base + coloured gain)</p>
      </div>

      <div class="hsc-subsec">
        <div class="hsc-sec-line">
          <b>Upstream Codex fixes</b>
          <span><code>#51209</code> BM25 · <code>#57462</code> desc first</span>
        </div>

        <div v-for="r in data.codexFixes" :key="r.label" class="hsc-compact-row">
          <div class="hsc-clabel">
            <strong>{{ r.label }}</strong>
            <span>{{ r.label === 'Codex PTC top-5' ? 'Terra · n=50 live' : 'Terra · n=316' }}</span>
          </div>
          <div class="hsc-track hsc-track-lg">
            <span class="hsc-base" :style="{ width: `${r.before}%` }" />
            <span
              class="hsc-gain is-codex-gain"
              :style="{ left: `${r.before}%`, width: `${r.after - r.before}%` }"
            />
          </div>
          <strong class="hsc-dnums">{{ r.before }}% → {{ r.after }}%</strong>
        </div>
      </div>

      <div class="hsc-subsec hsc-subsec-div">
        <div class="hsc-sec-line">
          <b>Our server text &amp; description pass</b>
          <span>PR <code>#283</code> + <code>ptc-descriptions</code></span>
        </div>

        <div v-for="r in data.ourTweaks" :key="r.label" class="hsc-compact-row">
          <div class="hsc-clabel">
            <strong>{{ r.label }}</strong>
            <span>{{ r.label.includes('Codex') ? 'held-out any@k · n=78' : '84-char instr + vocab · n=316' }}</span>
          </div>
          <div class="hsc-track hsc-track-lg">
            <span class="hsc-base" :style="{ width: `${r.before}%` }" />
            <span
              class="hsc-gain is-seo-gain"
              :style="{ left: `${r.before}%`, width: `${r.after - r.before}%` }"
            />
          </div>
          <strong class="hsc-dnums is-teal">{{ r.before }}% → {{ r.after }}%</strong>
        </div>
      </div>

      <p class="hsc-foot">
        <code>234 → 139 KB</code> schema shrink cut OpenCode signature cost <b>32k → 23k</b> tok.
      </p>
    </section>
  </div>
</template>

<style scoped>
.hsc-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  font-family: var(--font-read);
}

.hsc-card {
  background: var(--paper);
  border: 2px solid var(--petrol);
  border-radius: 12px;
  padding: 9px 12px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.hsc-head {
  border-bottom: 2px solid var(--line);
  padding-bottom: 4px;
}

.slidev-layout .hsc-head h3 {
  font-family: var(--font-display);
  font-weight: 900;
  font-size: 17px;
  line-height: 1.1;
  letter-spacing: -0.025em;
  color: var(--petrol);
  margin: 0;
}

.slidev-layout .hsc-head p {
  margin: 2px 0 0;
  font-size: 11.5px;
  line-height: 1.15;
  color: var(--ink-muted);
}

.hsc-groups {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.hsc-group {
  display: grid;
  grid-template-columns: 106px 1fr;
  gap: 6px;
  align-items: center;
  padding-bottom: 4px;
  border-bottom: 2px solid rgba(8, 44, 52, 0.08);
}

.hsc-group:last-child {
  border-bottom: 0;
  padding-bottom: 0;
}

.hsc-gtitle strong {
  display: block;
  font-size: 12.5px;
  font-weight: 800;
  line-height: 1.12;
  color: var(--petrol);
}

.hsc-gtitle span {
  display: block;
  font: 500 10px/1.15 var(--font-code);
  color: var(--ink-muted);
}

.hsc-bars {
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.hsc-bar-row {
  display: grid;
  grid-template-columns: 54px 1fr 32px 66px;
  gap: 5px;
  align-items: center;
}

.hsc-tier {
  font-size: 11px;
  font-weight: 700;
  color: var(--petrol);
  text-align: right;
  white-space: nowrap;
}

.hsc-track {
  position: relative;
  height: 9px;
  background: var(--ivory-deep);
  border: 2px solid var(--petrol);
  border-radius: 4px;
  overflow: hidden;
}

.hsc-track-lg {
  height: 11px;
}

.hsc-fill {
  display: block;
  height: 100%;
}

.hsc-fill.is-large {
  background: var(--petrol);
}

.hsc-fill.is-mid {
  background: var(--teal);
}

.hsc-fill.is-small {
  background: rgba(39, 124, 128, 0.58);
}

.hsc-fill.is-warn {
  background: var(--orange);
}

.hsc-val {
  font-size: 11.5px;
  font-weight: 900;
  color: var(--petrol);
  font-variant-numeric: tabular-nums;
  text-align: right;
}

.hsc-val.is-warn-txt {
  color: var(--orange);
}

.hsc-web-flag {
  font: 500 9.8px/1.1 var(--font-code);
  color: var(--orange);
  white-space: nowrap;
}

.hsc-web-pad {
  display: block;
}

.hsc-subsec {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.hsc-subsec-div {
  padding-top: 5px;
  border-top: 2px solid var(--line);
}

.hsc-sec-line {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 6px;
  font-size: 11.8px;
  color: var(--petrol);
  white-space: nowrap;
}

.hsc-sec-line span {
  font-size: 10.5px;
  color: var(--ink-muted);
}

.hsc-compact-row {
  display: grid;
  grid-template-columns: 136px 1fr 76px;
  gap: 7px;
  align-items: center;
}

.hsc-clabel strong {
  display: block;
  font-size: 12px;
  font-weight: 800;
  line-height: 1.12;
  color: var(--petrol);
  white-space: nowrap;
}

.hsc-clabel span {
  display: block;
  font-size: 10px;
  line-height: 1.12;
  color: var(--ink-muted);
  white-space: nowrap;
}

.hsc-base {
  position: absolute;
  left: 0;
  top: 0;
  bottom: 0;
  background: rgba(8, 44, 52, 0.24);
}

.hsc-gain {
  position: absolute;
  top: 0;
  bottom: 0;
}

.hsc-gain.is-codex-gain {
  background: var(--petrol);
}

.hsc-gain.is-seo-gain {
  background: var(--teal);
}

.hsc-dnums {
  font-size: 11.5px;
  font-weight: 900;
  color: var(--petrol);
  font-variant-numeric: tabular-nums;
  text-align: right;
  white-space: nowrap;
}

.hsc-dnums.is-teal {
  color: var(--teal);
}

.slidev-layout .hsc-foot {
  margin: auto 0 0;
  padding-top: 4px;
  border-top: 2px solid var(--line);
  font-size: 11.3px;
  line-height: 1.2;
  color: var(--ink-muted);
}

.slidev-layout .hsc-foot b {
  color: var(--petrol);
  font-weight: 800;
}

.slidev-layout .hsc-card code {
  font: 500 10.5px/1.1 var(--font-code);
  background: var(--ivory-deep);
  color: var(--petrol);
  padding: 1px 4px;
  border-radius: 4px;
  white-space: nowrap;
}
</style>
