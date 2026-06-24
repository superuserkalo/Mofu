# Options

Options control provider call parameters per model and per stage. They are the
same model-call primitive that future `fusion_graph` recipes will use.

Use them when one provider needs a different setting from the rest of the panel.
For example, Kimi K2.7 Code may need `temperature: 1.0`, while DeepSeek coding
and judge calls usually want `temperature: 0.0`.

## Inline Model Options

Panel entries can still be plain strings, or they can be objects with `model` and
`options`.

```yaml
models:
  mofu/chinese-coder-pro:
    type: fusion
    panel:
      - model: opencode/kimi-k2.7-code
        options:
          temperature: 1.0
      - model: opencode/deepseek-v4-pro
        options:
          temperature: 0.0
      - model: opencode/glm-5.2
        options:
          temperature: 0.2
```

For convenience, option keys may also be written inline:

```yaml
panel:
  - model: opencode/kimi-k2.7-code
    temperature: 1.0
    thinking: high
```

## Model Defaults

Use the fusion model's `options` block to set defaults by source ref or concrete
model id. Inline panel options override these defaults.

```yaml
models:
  mofu/chinese-coder-pro:
    type: fusion
    options:
      opencode/kimi-k2.7-code:
        temperature: 1.0
      opencode/deepseek-v4-pro:
        temperature: 0.0
    panel:
      - opencode/kimi-k2.7-code
      - opencode/deepseek-v4-pro
```

## Stage Defaults

Use `stages` to set defaults for a whole stage. Model-specific options override
stage defaults.

```yaml
models:
  mofu/chinese-coder-pro:
    type: fusion
    stages:
      panel:
        top_p: 0.95
      judge:
        temperature: 0.0
        thinking: max
      synth:
        temperature: 0.2
        reasoning_effort: high
```

Stage names currently recognized by `type: fusion` are `panel`, `judge`,
`action_judge`, `synth`, and `synthesizer`.

## Judge And Synthesizer Options

`judge` and `synthesizer` can also use the same model-call object shape:

```yaml
judge:
  model: opencode/deepseek-v4-pro
  options:
    temperature: 0.0

synthesizer:
  model: opencode/glm-5.2
  options:
    temperature: 0.2
    thinking: high
```

## Direct Model Options

Direct models can set options too. Request-level values from the OpenAI-compatible
API override direct-model config defaults.

```yaml
models:
  mofu/kimi:
    type: direct
    model: opencode/kimi-k2.7-code
    options:
      temperature: 1.0
```

## Passthrough

Known options include `temperature`, `top_p`, `stop`, `response_format`,
`reasoning_effort`, `thinking`, `max_tokens`, and `timeout`. Extra keys are
preserved and passed to LiteLLM for provider-specific features.

Mofu does not pretend every provider supports the same thinking controls. If a
provider ignores or rejects a field, adjust that model's options.
