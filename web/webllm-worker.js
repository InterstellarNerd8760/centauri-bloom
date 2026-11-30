import { CreateMLCEngine, deleteModelAllInfoInCache, hasModelInCache } from '@mlc-ai/web-llm';
import { browserModels } from './models.js';

let engine;
let stopped = false;
let hidden = false;
let economy = false;

function stop() {
  stopped = true;
  if (engine) void engine.interruptGenerate();
}

async function load(msg, post) {
  const adapter = await self.navigator.gpu?.requestAdapter();
  if (!adapter?.features.has('shader-f16')) {
    throw new Error('Qwen needs a WebGPU device with 16-bit shader support');
  }

  const cached = await hasModelInCache(msg.modelId);
  if (!cached && !msg.approved) {
    post({ type: 'needs-download' });
    return;
  }

  engine = await CreateMLCEngine(msg.modelId, {
    initProgressCallback: ({ progress }) => post({
      type: 'progress-load',
      progress: Number.isFinite(progress) ? Math.max(0, Math.min(1, progress)) : null
    })
  });
  post({ type: 'loaded', cached });
}

async function generate(msg, post) {
  if (!engine) throw new Error('No model is loaded');
  economy = msg.economy;
  stopped = economy && hidden;
  const start = performance.now();
  let text = '';
  let count = 0;
  let finish = null;

  try {
    if (!stopped) {
      const chunks = await engine.chat.completions.create({
        messages: msg.messages,
        temperature: msg.temp,
        max_tokens: msg.limit,
        stream: true,
        stream_options: { include_usage: true }
      });
      for await (const chunk of chunks) {
        if (stopped) stop();
        const choice = chunk.choices[0];
        if (choice?.delta?.content && !stopped) {
          text += choice.delta.content;
          post({ type: 'token', text });
        }
        finish = choice?.finish_reason ?? finish;
        count = chunk.usage?.completion_tokens ?? count;
      }
    }
  } finally {
    economy = false;
  }

  const rate = count / Math.max(0.001, (performance.now() - start) / 1000);
  const reason = stopped ? 'Stopped' : finish === 'length' ? 'Length limit' : 'End of reply';
  post({ type: 'done', text: text.trim(), count, units: 'tokens', rate, reason });
}

self.onmessage = async ({ data: msg }) => {
  const post = payload => self.postMessage({ ...payload, requestId: msg.requestId });
  try {
    switch (msg.type) {
      case 'load':
        await load(msg, post);
        break;
      case 'generate':
        await generate(msg, post);
        break;
      case 'stop':
        stop();
        break;
      case 'hidden':
        hidden = msg.hidden;
        if (hidden && economy) stop();
        break;
      case 'clearCache':
        await Promise.all(browserModels.map(model => deleteModelAllInfoInCache(model.webllmId)));
        post({ type: 'cleared', ok: true });
        break;
    }
  } catch (err) {
    post({ type: 'error', message: err.message });
  }
};
