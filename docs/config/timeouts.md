# Timeouts

Fusion models have two timeout controls: one per backend call and one optional
wall-clock cap for the whole fusion request.

```yaml
models:
  mofu/fusion-coder:
    type: fusion
    panel:
      - channel:frontier_coder
      - channel:chinese_coder
    judge: judge:best
    synthesizer: channel:frontier_coder
    timeout_seconds: 45
    request_timeout_seconds: 90
```

## Fields

| field | scope | default | meaning |
| --- | --- | --- | --- |
| `timeout_seconds` | each panel, judge, and synthesizer backend call | `120` | Passed to the backend call as its timeout. |
| `request_timeout_seconds` | the full panel plus judge plus final output pipeline | `null` | Optional hard cap around the whole fusion request. `null` means off. |

`timeout_seconds` applies separately to each call. Panel calls run in parallel,
then the judge and synthesizer stages may each spend up to the same per-call cap.

`request_timeout_seconds` is a ceiling around the entire fusion pipeline. It does
not add latency to normal requests; it only interrupts requests that exceed the
configured wall-clock cap.

## Trade-off

Lower `timeout_seconds` fails individual slow providers sooner, which can improve
tail latency but may discard a high-quality slow answer. Lower
`request_timeout_seconds` gives clients a predictable failure bound, but it can
cut off long reasoning or overloaded providers.

Use both together when an agent asks to make Mofu fail faster:

```yaml
models:
  mofu/fusion-fast-fail:
    type: fusion
    preset: fast
    panel:
      - channel:frontier_fast
    output: pick
    timeout_seconds: 20
    request_timeout_seconds: 30
```
