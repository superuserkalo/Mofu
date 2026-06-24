# Quorum

By default a fusion panel waits for every member. `min_panel` lets it proceed
once a fraction of the panel succeeds, then cancels the slowest stragglers. It is
a latency lever and is off by default.

| field | default | meaning |
| --- | --- | --- |
| `min_panel` | `1.0` | Fraction of panel successes to wait for. `0.66` of 3 means 2 successes. |
| `straggler_grace_seconds` | `0.0` | After quorum is met, wait this long for the rest before cancelling. |

Rules:

- Counts successes, not completed calls. A failed panel member does not satisfy
  quorum.
- Uses `ceil(min_panel * panel_size)`.
- Floors at `min(2, panel_size)` so multi-model fusion keeps at least two
  successful answers when more are still pending.
- Returns completed results in original panel order, preserving priority.
- Drops whichever member is slowest on that request, not a fixed model.

```yaml
models:
  mofu/fast-fusion:
    type: fusion
    panel:
      - opencode/deepseek-v4-flash
      - opencode/kimi-k2.7-code
      - opencode/mimo-v2.5
    min_panel: 0.66
    straggler_grace_seconds: 4
```

Keep `min_panel` modest, such as `0.66` to `0.8`, on quality recipes. For maximum
quality, leave it at `1.0`.
