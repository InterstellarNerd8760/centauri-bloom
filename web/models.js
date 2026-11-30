export const browserModels = [
  ['qwen2.5-0.5b-instruct', 'Qwen2.5 0.5B Instruct', 'Qwen2.5-0.5B-Instruct-q4f16_1-MLC', 265, true],
  ['smollm2-360m-instruct', 'SmolLM2 360M Instruct', 'SmolLM2-360M-Instruct-q4f32_1-MLC', 194, false],
  ['smollm2-135m-instruct', 'SmolLM2 135M Instruct', 'SmolLM2-135M-Instruct-q0f16-MLC', 257, true],
  ['tinyllama-1.1b-chat', 'TinyLlama 1.1B Chat', 'TinyLlama-1.1B-Chat-v1.0-q4f16_1-MLC', 591, true],
  ['qwen3-0.6b', 'Qwen3 0.6B', 'Qwen3-0.6B-q4f16_1-MLC', 331, true],
  ['qwen3.5-0.8b', 'Qwen3.5 0.8B', 'Qwen3.5-0.8B-q4f16_1-MLC', 417, true]
].map(([id, name, webllmId, downloadMiB, requiresF16]) => ({
  id, name, webllmId, downloadMiB, requiresF16,
  runtime: 'webllm', kind: 'chat', license: 'Apache-2.0'
}));
