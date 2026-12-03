<template>
  <div class="irl">
    <div class="irl-diagram" role="img" aria-label="Two-tier evaluation loop: mine real prompts, capture first step once, then replay edits offline for zero dollars against four client search oracles.">
      <div class="irl-left">
        <div class="irl-top-track">
          <div class="irl-box irl-deep">
            <strong>1. Mine real prompts</strong>
            <span>460k MCP logs → 339 v1 cases</span>
          </div>
          <span class="irl-arrow" aria-hidden="true">→</span>
          <div class="irl-box irl-deep">
            <strong>2. Capture first step once</strong>
            <span>freeze 632 fx + 189 Codex queries</span>
          </div>
        </div>

        <div class="irl-bot-track">
          <div class="irl-box irl-paper">
            <strong>Edit descriptions, schemas &amp; enums</strong>
            <span>tune on 237 dev · freeze · check 102 held-out once</span>
          </div>
        </div>
      </div>

      <div class="irl-mid-arrows" aria-hidden="true">
        <span class="irl-arr-in">→</span>
        <span class="irl-arr-loop">⇄</span>
      </div>

      <div class="irl-oracle">
        <strong>3. Offline oracle replay ($0 · ~60 s)</strong>
        <ul>
          <li><code>codex-oracle</code> <span>JS filter &amp; BM25</span></li>
          <li><code>fx-oracle</code> <span>weighted BM25</span></li>
          <li><code>opencode</code> <span>2k-token budget</span></li>
          <li><code>claude-code</code> <span>exact select:name</span></li>
        </ul>
      </div>
    </div>

    <div class="irl-findings">
      <div class="irl-row">
        <strong>82% → 92%</strong>
        <div>
          <h3>Keyword-stuffed server instructions hurt BM25</h3>
          <p>Codex and fx append server instructions to every tool; cutting generic terms raised Codex dev hits (23/28 → 26/28).</p>
        </div>
      </div>
      <div class="irl-row">
        <strong>Enums stay</strong>
        <div>
          <h3>Enum values act as search terms; user words beat spec words</h3>
          <p>Turning enums into plain strings lost fx BM25 hits (272 → 265) and was reverted; missing query words were added up front.</p>
        </div>
      </div>
      <div class="irl-row">
        <strong>46 → 45 / 50</strong>
        <div>
          <h3>Being found is not finishing the task</h3>
          <p>Codex <code>tool_search</code> lifted top-5 exposure from 12% to 92% (6/50 → 46/50), while live task completions stayed flat.</p>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.irl {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.irl-diagram {
  display: grid;
  grid-template-columns: 1fr 28px 288px;
  gap: 6px;
  align-items: stretch;
}

.irl-left {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.irl-top-track {
  display: grid;
  grid-template-columns: 1fr 22px 1.12fr;
  gap: 4px;
  align-items: center;
}

.irl-bot-track {
  display: flex;
  justify-content: flex-end;
}

.irl-bot-track .irl-box {
  width: 78%;
}

.irl-box {
  border: 2px solid var(--petrol);
  border-radius: 10px;
  padding: 7px 12px;
  text-align: center;
}

.irl-deep {
  background: var(--ivory-deep);
}

.irl-paper {
  background: var(--paper);
}

.irl-box strong {
  display: block;
  font: 900 15px/1.15 var(--font-voice);
  letter-spacing: -0.025em;
  color: var(--petrol);
}

.irl-box span {
  display: block;
  margin-top: 2px;
  font: 600 12px/1.2 var(--font-read);
  color: var(--ink-muted);
}

.irl-arrow,
.irl-mid-arrows span {
  font: 900 18px/1 var(--font-code);
  color: var(--petrol);
  text-align: center;
}

.irl-mid-arrows {
  display: flex;
  flex-direction: column;
  justify-content: space-around;
  align-items: center;
}

.irl-arr-loop {
  color: var(--teal) !important;
  font-size: 20px !important;
}

.irl-oracle {
  background: var(--petrol);
  border: 2px solid var(--petrol);
  border-radius: 12px;
  padding: 8px 14px;
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 5px;
}

.irl-oracle strong {
  font: 900 14.5px/1.15 var(--font-voice);
  letter-spacing: -0.02em;
  color: var(--ivory);
}

.slidev-layout .irl-oracle ul {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.slidev-layout .irl-oracle li {
  margin: 0;
  padding: 0;
  display: flex;
  justify-content: space-between;
  gap: 8px;
  font: 500 12px/1.25 var(--font-code);
  color: rgba(255, 247, 232, 0.78);
}

.slidev-layout .irl-oracle li::before {
  display: none;
  content: none;
}

.slidev-layout .irl-oracle code {
  font: 500 12px/1.2 var(--font-code);
  background: transparent;
  color: var(--ivory);
  padding: 0;
}

.irl-findings {
  display: flex;
  flex-direction: column;
  gap: 7px;
}

.irl-row {
  display: grid;
  grid-template-columns: 128px 1fr;
  gap: 14px;
  align-items: center;
  padding: 8px 14px;
  background: var(--paper);
  border: 2px solid var(--petrol);
  border-radius: 10px;
}

.irl-row strong {
  font: 900 20px/1 var(--font-voice);
  letter-spacing: -0.03em;
  color: var(--teal);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.slidev-layout .irl-row h3 {
  margin: 0 0 2px;
  font: 800 15.5px/1.15 var(--font-read);
  color: var(--petrol);
}

.slidev-layout .irl-row p {
  margin: 0;
  font: 500 13px/1.28 var(--font-read);
  color: var(--ink-muted);
}

.slidev-layout .irl-row code {
  font: 500 12px/1 var(--font-code);
  color: var(--petrol);
  background: var(--ivory-deep);
  padding: 1px 5px;
  border-radius: 4px;
}
</style>
