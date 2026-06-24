# Judges

A judge is a named model reference used by fusion models with
`output: synthesize`. The judge compares panel outputs and guides the final
synthesis step.

Judge keys normally include the `judge:` prefix, and fusion models reference that
same key with `judge: judge:NAME`.

```yaml
judges:
  judge:best:
    model: channel:frontier_coder
    use_for:
      - hard coding
      - architecture
      - debugging

models:
  mofu/fusion-coder:
    type: fusion
    panel:
      - channel:frontier_coder
      - channel:chinese_coder
    judge: judge:best
    synthesizer: channel:frontier_coder
```

## Fields

| field | type | default | meaning |
| --- | --- | --- | --- |
| `model` | string | required | Model reference for the judge. Can be a channel, alias, concrete LiteLLM id, OpenCode id, or local id. |
| `use_for` | list of strings | `[]` | Human-readable labels documenting what this judge is intended for. |

## Output mode interaction

- `output: synthesize` uses the configured `judge` when it resolves.
- `output: merged` skips judge execution.
- `output: pick` skips judge execution.

`judge` defaults to `judge:best` on fusion models. If it is set to an empty value
or cannot resolve, Mofu can still run the panel and synthesis path without a
judge result.

## Trade-off

A stronger judge can improve selection and synthesis quality, but it adds one
more model call in `output: synthesize` mode. For speed or cost-sensitive models,
use `output: merged` or `output: pick`, or point `judge` at a cheaper channel.
