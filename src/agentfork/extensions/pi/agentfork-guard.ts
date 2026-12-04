/**
 * AgentFork Context Guard extension for Pi coding agent (~/.pi/agent/extensions/).
 *
 * Watches `turn_end` usage and displays a lightweight reminder once context
 * crosses 180k / 260k tokens, resetting automatically after compaction (<140k).
 */

const WARN_TOKENS = 180_000;
const URGENT_TOKENS = 260_000;
const RESET_TOKENS = 140_000;

export default function agentforkGuard(pi: any) {
  let lastTier = 0;

  pi.on("turn_end", (event: any, ctx: any) => {
    const usage = event?.message?.usage;
    if (!usage) return;
    const contextTokens =
      Number(usage.input || 0) +
      Number(usage.cacheRead || 0) +
      Number(usage.cacheWrite || 0);
    if (contextTokens <= 0) return;

    if (contextTokens < RESET_TOKENS) {
      lastTier = 0;
      return;
    }

    const tier = contextTokens >= URGENT_TOKENS ? 2 : contextTokens >= WARN_TOKENS ? 1 : 0;
    if (tier === 0 || tier <= lastTier) return;
    lastTier = tier;

    const k = Math.round(contextTokens / 1000);
    const msg =
      tier >= 2
        ? `[AgentFork] Context reached ${k}k (>260k). Run /compact or fork a fresh worker now.`
        : `[AgentFork] Context reached ${k}k (near 200k). Consider /compact or handing off to a fresh worker.`;

    if (ctx?.ui?.notify) {
      ctx.ui.notify(msg, tier >= 2 ? "error" : "warning");
    }
  });
}
