# Generic OpenAI-compatible setup

Any client that speaks the OpenAI chat-completions API can use Mofu. Start the
server (`mofu serve`), then configure your client with:

```txt
Base URL: http://localhost:8787/v1
API key:  mofu-local
Model:    mofu/fusion-coder
```

Other models you can select:

```txt
mofu/fast
mofu/fusion-coder
mofu/fusion-architect
mofu/fusion-budget      # cheapest — good for your first test
mofu/local-private
```

Quick check with curl:

```bash
curl http://localhost:8787/v1/chat/completions \
  -H "Authorization: Bearer mofu-local" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mofu/fusion-budget",
    "messages": [{"role": "user", "content": "Write a function to reverse a linked list."}]
  }'
```

Run `mofu export generic-openai` to print these values for your current config.
