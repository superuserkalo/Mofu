# Channels

A channel is an ordered candidate list for a role. Mofu resolves
`channel:NAME` to the first candidate whose provider key is present and whose
concrete model is not in cooldown.

Channel names are stored under the top-level `channels` mapping without the
`channel:` prefix. References use the prefix.

```yaml
channels:
  frontier_coder:
    strategy: latest_best_available
    candidates:
      - anthropic/claude-opus-latest
      - openai/gpt-latest
      - opencode/glm-5.2

models:
  mofu/fast-coder:
    type: direct
    model: channel:frontier_coder
```

## Fields

| field | type | default | meaning |
| --- | --- | --- | --- |
| `strategy` | string | `latest_best_available` | Label for the channel's selection intent. Current routing still uses the ordered candidate list. |
| `candidates` | list of strings | `[]` | Ordered model references. Each entry can be a LiteLLM id, a local id, an OpenCode id, or a Mofu alias. |

## Where channels can be used

Use `channel:NAME` anywhere a model reference is expected:

- `models.NAME.model` for `type: direct`.
- `models.NAME.panel[]` for `type: fusion`.
- `models.NAME.synthesizer` for `type: fusion`.
- `judges.KEY.model`.

In a fusion `panel`, a channel contributes at most one concrete model: its first
available candidate.

## Trade-off

Channels make partial-key setups resilient. A user can keep several providers in
the config and Mofu will pick the first one that is actually usable in the
current environment.

The ordering matters. Put preferred models first, and put cheaper or faster
fallbacks later unless they should win by default.
