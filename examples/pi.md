# Pi Agent setup

Add Mofu to Pi Agent as a custom OpenAI-compatible provider.

1. Make sure `mofu serve` is running.
2. Add this provider block to your Pi config:

```json
{
  "providers": {
    "mofu": {
      "baseUrl": "http://localhost:8787/v1",
      "api": "openai-completions",
      "apiKey": "mofu-local",
      "models": [
        {
          "id": "fusion-coder",
          "name": "Mofu Fusion Coder",
          "input": ["text"],
          "contextWindow": 200000,
          "maxTokens": 8192
        }
      ]
    }
  }
}
```

3. Select model `mofu/fusion-coder` (provider: `mofu`) in Pi.

Run `mofu export pi` to print this for your current config.
