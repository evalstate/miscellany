<script setup lang="ts">
import { computed } from "vue";
import { useIsSlideActive } from "@slidev/client";

type Box = [number, number, number, number]; // [x, y, w, h] on 980x552 canvas
const props = defineProps<{ stage: number; heading?: string }>();
const active = useIsSlideActive();
const base = import.meta.env.BASE_URL;

const focus = computed(() => (props.stage === 1 || props.stage === 2 ? props.stage : 0));

const blogBox: Box = [16, 72, 434, 231]; // 2400x1280 -> 1.875
const effDesk: Box = [16, 314, 356, 196]; // 1800x990 -> 1.818
const effZoom: Box = [90, 66, 800, 440];
const paretoDesk: Box = [506, 14, 458, 397]; // 1800x1560 -> 1.154
const paretoZoom: Box = [232, 58, 516, 447];
const qwenBox: Box = [386, 424, 578, 86];

function boxStyle(box: Box, z: number) {
  const [x, y, w, h] = box;
  return {
    left: `${(x / 980) * 100}%`,
    top: `${(y / 552) * 100}%`,
    width: `${(w / 980) * 100}%`,
    height: `${(h / 552) * 100}%`,
    zIndex: z,
  };
}
</script>

<template>
  <div class="launch-desk" :class="{ 'is-active': active, 'is-focused': focus > 0 }">
    <h1>{{ heading || "Harness adapters: launched" }}</h1>

    <div class="launch-desk-papers" aria-label="Harness adapters blog launch and Inkling-2-Mini evaluation charts">
      <figure class="launch-desk-paper hal-paper-blog" :style="boxStyle(blogBox, 1)">
        <img :src="`${base}screens/harness-adapters-blog-top.png`" alt="Introducing harness adapters blog post header, published 20 November 2026" />
      </figure>

      <figure
        class="launch-desk-paper hal-paper-white"
        :class="{ 'is-selected': focus === 1 }"
        :style="boxStyle(focus === 1 ? paretoZoom : paretoDesk, focus === 1 ? 6 : 2)"
      >
        <img :src="`${base}screens/harness-adapters/inkling-cost-sbp.png`" alt="Inkling-2-Mini Hermes adapter Pareto shift on SWE-bench Pro: 72.0% to 84.0% pass@3 with fewer tokens and turns" />
      </figure>

      <figure
        class="launch-desk-paper hal-paper-white"
        :class="{ 'is-selected': focus === 2 }"
        :style="boxStyle(focus === 2 ? effZoom : effDesk, focus === 2 ? 6 : 3)"
      >
        <img :src="`${base}screens/harness-adapters/inkling-efficiency.png`" alt="Inkling-2-Mini Hermes adapter efficiency: -22% to -25% tool calls, -37% to -40% output tokens" />
      </figure>

      <div class="launch-desk-paper hal-qwen-card" :style="boxStyle(qwenBox, 2)">
        <strong>Qwen3.8-27B · 20 Nov blog</strong>
        <span>Pi TB 2.1: <b>39% → 55%</b> (2.9k → 1.5k tok) · Super-adapter: <b>39.5% → 49.0%</b> off / <b>55.5% → 63.5%</b> thinking on</span>
      </div>
    </div>

    <div class="launch-desk-scrim" :class="{ on: focus > 0 }" aria-hidden="true"></div>

    <div class="launch-desk-receipt" aria-live="polite">
      <Receipt
        v-if="focus === 1"
        n="51 SWE-bench Pro tasks × 3 attempts"
        date="Dec 2026"
        model="Inkling-2-Mini vs Hermes adapter (step 180, LoRA r=32)"
        harness="Hermes Agent v0.22.6"
        source="harness-hub/Inkling-2-Mini-hermes-adapted · developer-reported"
      />
      <Receipt
        v-else-if="focus === 2"
        n="34 TB 2.1 + 18 SWE-bench Pro tasks solved by both"
        date="Dec 2026"
        model="Inkling-2-Mini vs Hermes adapter"
        harness="Hermes Agent v0.22.6"
        source="harness-hub/Inkling-2-Mini-hermes-adapted · 95% bootstrap intervals"
      />
      <Receipt
        v-else
        source="huggingface.co/blog/harness-adapters-at-scale (20 Nov 2026) · harness-hub/Inkling-2-Mini-hermes-adapted · developer-reported figures"
      />
    </div>
  </div>
</template>

<style scoped>
.hal-paper-blog {
  background: #0b0f19;
}
.hal-paper-blog img {
  object-fit: cover;
  object-position: top center;
}
.hal-paper-white {
  background: #ffffff;
}
.hal-qwen-card {
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 2px;
  padding: 6px 14px;
  background: var(--petrol);
  color: var(--ivory);
  font-family: var(--font-read);
}
.hal-qwen-card strong {
  font-size: 13px;
  font-weight: 900;
  color: var(--ivory);
  line-height: 1.15;
}
.hal-qwen-card span {
  font-size: 12.5px;
  line-height: 1.25;
  color: rgba(255, 247, 232, 0.9);
  font-variant-numeric: tabular-nums;
}
.hal-qwen-card b {
  font-weight: 800;
  color: var(--ivory);
}
</style>
