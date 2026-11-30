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
