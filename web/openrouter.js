// A user-supplied key lives only in the connected backend's memory.
export function createOpenRouterBackend(key, model) {
  let controller;
  let economy = false;

  return {
    dispose() { controller?.abort(); key = ''; },
    stop() { controller?.abort(); },
    setHidden(hidden) { if (hidden && economy) controller?.abort(); },

    async generate(options, onEvent) {
      controller = new AbortController();
      economy = options.economy;
      const started = performance.now();
      let text = '';
      let count = 0;
      let reason = 'End of reply';

      try {
        const response = await fetch('https://openrouter.ai/api/v1/chat/completions', {
          method: 'POST',
          headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model, messages: options.messages, stream: true,
            max_tokens: options.limit, temperature: options.temp
          }),
          signal: controller.signal,
          credentials: 'omit',
          redirect: 'error',
          referrerPolicy: 'no-referrer',
          cache: 'no-store'
        });
        if (!response.ok) {
          const detail = {
            401: 'Check your OpenRouter key.', 402: 'Check your OpenRouter credits.',
            403: 'Check your OpenRouter account permissions.', 429: 'Try again after the rate limit resets.'
          }[response.status];
          throw new Error(`OpenRouter HTTP ${response.status}.${detail ? ' ' + detail : ''}`);
        }
        if (!response.body || !response.headers.get('Content-Type')?.includes('text/event-stream')) {
          throw new Error('OpenRouter did not return a stream.');
        }

        let buffer = '';
        let complete = false;
        stream: for await (const chunk of response.body.pipeThrough(new TextDecoderStream())) {
          buffer += chunk;
          let newline;
          while ((newline = buffer.indexOf('\n')) !== -1) {
            const line = buffer.slice(0, newline).trimEnd();
            buffer = buffer.slice(newline + 1);
            if (!line.startsWith('data:')) continue;
            const data = line.slice(5).trim();
            if (data === '[DONE]') { complete = true; break stream; }

            const event = JSON.parse(data);
            const choice = event.choices?.[0];
            if (event.error || choice?.finish_reason === 'error') {
              throw new Error('OpenRouter reported an error during generation.');
            }
            if (choice?.delta?.content) {
              text += choice.delta.content;
              onEvent({ text });
            }
            if (choice?.finish_reason === 'length') reason = 'Length limit';
            count = event.usage?.completion_tokens ?? count;
          }
        }
        if (!complete) throw new Error('The OpenRouter stream ended early.');
      } catch (err) {
        if (!controller.signal.aborted) throw err;
        reason = 'Stopped';
      } finally {
        controller.abort();
        controller = null;
        economy = false;
      }

      const rate = count / Math.max(0.001, (performance.now() - started) / 1000);
      return { text: text.trim(), count, units: 'tokens', rate, reason };
    }
  };
}
