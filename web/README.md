# Bloom Hub

Bloom Hub runs inference in the browser. The default is the newest Bloom chat
model (today, the newest Chat 0.3 fine-tune). The Chat fine-tunes are all Chat 0.3 versions (labelled by HF PR). Every Bloom version stays selectable in the
model picker. If no chat model is found, the default falls back to the newest
Text model. The picker also offers six WebLLM models
on devices with compatible WebGPU support.

```sh
cd web
npm ci
npm run dev
```

Open [localhost:8788](http://localhost:8788). Run `npm run build` to generate
`dist/` and `npm run preview` to serve the built app. Model weights load from
their publishers at runtime.

The original chat UI and Bloom inference engine came from
[personal-site](https://github.com/InterstellarNerd8760/personal-site/tree/3357091d8e74eaafde03b5b97d85fc6a1d0d32dd).
The app uses the existing chat, settings, and cache keys, so data stored on
`chat.westonrosch.com` stays available when that hostname switches to this app.
Browser history on `westonrosch.com/chat/` belongs to the apex domain and is
separate.

For the existing personal-site Worker, build with `npm run build -- --base=/chat/`
and serve those assets under `/chat/`. This keeps both chat addresses and their
browser history accessible while the hub's source lives here. The standalone
Worker config can also serve `dist/` directly when built with the default base.
The production hosts submit explicit Bloom ratings to the existing API at
`westonrosch.com/api/bloom-ratings`. Other hosts keep ratings in the browser.

## OpenRouter

Open Settings, enter a model ID from the [OpenRouter catalog](https://openrouter.ai/models)
and a personal OpenRouter API key, then select **Use OpenRouter**. Send a message
to verify the connection. This selection streams directly from OpenRouter.
Prompts leave your device when you send them, and charges go to the account
that owns the key. Disconnect or reload to clear the key from memory. The chat
itself stays in browser history, and API replies cannot be rated for Bloom
training.

## Small models for the browser

These WebLLM builds are in the pinned package's catalog. Download sizes are
approximate model artifact sizes. WebLLM's GPU memory estimates use a 4K context.

| Model | WebLLM variant | Download | Est. GPU memory | License | Role |
| --- | --- | ---: | ---: | --- | --- |
| Qwen2.5 0.5B Instruct | q4f16_1 | 265 MiB | 945 MB | Apache-2.0 | General chat |
| SmolLM2 360M Instruct | q4f16_1 | 194 MiB | 376 MB | Apache-2.0 | Next pick for low memory |
| SmolLM2 360M Instruct | q4f32_1 | 194 MiB | 580 MB | Apache-2.0 | Included for WebGPU devices without shader-f16 |
| SmolLM2 135M Instruct | q0f16 | 257 MiB | 360 MB | Apache-2.0 | Included as a comparison for Bloom |
| TinyLlama 1.1B Chat | q4f16_1 | 591 MiB | 697 MB | Apache-2.0 | Included with a 2K context |
| Qwen3 0.6B | q4f16_1 | 331 MiB | 1.4 GB | Apache-2.0 | Included for general chat |
| Qwen3.5 0.8B | q4f16_1 | 417 MiB | 1.6 GB | Apache-2.0 | Included for general chat |
| Qwen2.5 Coder 0.5B Instruct | q4f16_1 | 265 MiB | 945 MB | Apache-2.0 | Small coding option |
| Qwen2.5 1.5B Instruct | q4f16_1 | 828 MiB | 1.6 GB | Apache-2.0 | Larger desktop option |

See the [WebLLM catalog](https://webllm.mlc.ai/models/) and the
[SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct),
[Qwen Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), and
[Qwen Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) model cards.
