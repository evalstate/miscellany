<template>
  <div class="vc-wrap">
    <div class="vc-grid">
      <article class="vc-card">
        <h3>1 · Put every checked fact in the prompt</h3>
        <p class="vc-row vc-broke">
          <b>Broke:</b> Grader checked unstated phrasing, exact byte integers and verbatim PR titles.
        </p>
        <p class="vc-row vc-fix">
          <b>Fix:</b> Ship an explicit output contract and checklist in <code>instruction.md</code>.
        </p>
        <p class="vc-proof">
          <b>118 / 126</b> fail-everywhere runs were valid answers (score depressed to <b>77%</b>).
        </p>
      </article>

      <article class="vc-card">
        <h3>2 · Attack the grader with negative controls</h3>
        <p class="vc-row vc-broke">
          <b>Broke:</b> Looser regexes hit <b>92%</b> via partials &amp; memory guesses; dev tuning hit <b>68%</b> blind.
        </p>
        <p class="vc-row vc-fix">
          <b>Fix:</b> Gate on <code>oracle</code>, <code>nop</code> &amp; wrong-answer canaries + <code>atif-scan</code> grounding.
        </p>
        <p class="vc-proof">
          <b>0 / 592</b> false passes · held-out blind agreement rose <b>68% → 90%</b> (n=120).
        </p>
      </article>

      <article class="vc-card">
        <h3>3 · Snapshot live state, quarantine drift</h3>
        <p class="vc-row vc-broke">
          <b>Broke:</b> Live Hub likes &amp; top-N lists shifted mid-run; noisy rules blurred deltas.
        </p>
        <p class="vc-row vc-fix">
          <b>Fix:</b> Freeze <code>oracle_snapshot.json</code> pre-run and split bad tasks into a changelog.
        </p>
        <p class="vc-proof">
          <b>49 / 141</b> flaky or weakly grounded tasks quarantined → <b>92</b> clean tasks.
        </p>
      </article>

      <article class="vc-card">
        <h3>4 · Audit the container before the model</h3>
        <p class="vc-row vc-broke">
          <b>Broke:</b> Missing <code>HF_TOKEN</code> rate-limited CLI runs; a silent <b>24</b>-call cap hit fast-agent.
        </p>
        <p class="vc-row vc-fix">
          <b>Fix:</b> Read raw ATIF traces for passes and failures; equalise auth &amp; budgets first.
        </p>
        <p class="vc-proof">
          <b>74 / 141</b> CLI runs rate-limited · <b>13</b> silent budget stops caught in traces.
        </p>
      </article>
    </div>

    <div class="vc-rule-bar">
      <span>
        <b>Before scaling or RL:</b> <code>oracle</code> passes · <code>nop</code> fails · lazy shortcut fails · traces read
      </span>
      <code>huggingface.co/blog/agentic-evals</code>
    </div>
  </div>
</template>

<style scoped>
.vc-wrap {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.vc-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}

.vc-card {
  background: var(--paper);
  border: 2px solid var(--petrol);
  border-radius: 12px;
  padding: 9px 12px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.slidev-layout .vc-card h3 {
  font-family: var(--font-display);
  font-weight: 900;
  font-size: 17px;
  line-height: 1.12;
  letter-spacing: -0.025em;
  color: var(--petrol);
  margin: 0 0 1px;
}

.slidev-layout .vc-row {
  margin: 0;
  font-size: 12.8px;
  line-height: 1.28;
  color: var(--petrol);
  font-variant-numeric: tabular-nums;
}

.vc-broke b {
  color: var(--orange);
  font-weight: 800;
}

.vc-fix b {
  color: var(--teal);
  font-weight: 800;
}

.slidev-layout .vc-card code,
.slidev-layout .vc-rule-bar code {
  font: 500 11.5px/1.15 var(--font-code);
  background: var(--ivory-deep);
  color: var(--petrol);
  padding: 1px 5px;
  border-radius: 5px;
  white-space: nowrap;
}

.slidev-layout .vc-proof {
  margin: auto 0 0;
  padding-top: 5px;
  border-top: 2px solid var(--line);
  font-size: 12.3px;
  line-height: 1.22;
  color: var(--ink-muted);
  font-variant-numeric: tabular-nums;
}

.vc-proof b {
  color: var(--petrol);
  font-weight: 900;
}

.vc-rule-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  background: var(--ivory-deep);
  border: 2px solid var(--petrol);
  border-radius: 10px;
  padding: 6px 12px;
  font-size: 12.8px;
  line-height: 1.2;
  color: var(--petrol);
  white-space: nowrap;
}

.slidev-layout .vc-rule-bar > code {
  background: var(--paper);
  border: 2px solid var(--petrol);
  color: var(--teal);
  padding: 2px 8px;
  font-size: 12px;
}
</style>
