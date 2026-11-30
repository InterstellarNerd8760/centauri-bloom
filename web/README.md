# Bloom Hub

Bloom Hub runs inference in the browser. The default is the newest discovered Bloom
Chat checkpoint. The model picker also offers Qwen2.5 0.5B Instruct via WebLLM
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

The standalone Worker config serves only `dist/`. Test on a Workers preview
before reassigning `chat.westonrosch.com` from the personal-site Worker. The
`/chat/` aliases serve the same app and keep incoming model links working.
The canonical host submits explicit Bloom ratings to the existing API at
`westonrosch.com/api/bloom-ratings`. Local and preview hosts keep ratings in
the browser. Qwen replies have no training feedback controls.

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
| Qwen2.5 0.5B Instruct | q4f16_1 | 265 MiB | 945 MB | Apache-2.0 | In the draft hub |
| SmolLM2 360M Instruct | q4f16_1 | 194 MiB | 376 MB | Apache-2.0 | Next pick for low memory |
| SmolLM2 360M Instruct | q4f32_1 | 194 MiB | 580 MB | Apache-2.0 | Same model for WebGPU devices without shader-f16 |
| Qwen2.5 Coder 0.5B Instruct | q4f16_1 | 265 MiB | 945 MB | Apache-2.0 | Small coding option |
| Qwen2.5 1.5B Instruct | q4f16_1 | 828 MiB | 1.6 GB | Apache-2.0 | Larger desktop option |

See the [WebLLM catalog](https://webllm.mlc.ai/models/) and the
[SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct),
[Qwen Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), and
[Qwen Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) model cards.
