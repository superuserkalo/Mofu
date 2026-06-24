# Output Modes

A fusion model's `output` controls answer-turn behavior. The default keeps the
OpenRouter-style pipeline; the other modes trade quality for cost and latency.
Tool/action turns are unaffected: they select one tool call verbatim.

| `output` | shape | trade-off |
| --- | --- | --- |
| `synthesize` | panel -> judge -> synthesizer | Best quality; default behavior. |
| `merged` | panel -> synthesizer | One fewer call; MoA-style aggregation without structured judge signal. |
| `pick` | panel -> best successful panel member | Fastest and cheapest; no fusion authoring. |

```yaml
models:
  mofu/fast-fusion:
    type: fusion
    output: pick
    panel:
      - opencode/deepseek-v4-flash
      - opencode/kimi-k2.7-code
    judge: opencode/deepseek-v4-flash       # used by synthesize; ignored by merged/pick
    synthesizer: opencode/deepseek-v4-flash # used by synthesize/merged; ignored by pick
```

Use `synthesize` when quality matters most, `merged` when you want synthesis but
can skip the judge, and `pick` when the panel's top-priority successful answer is
good enough.
