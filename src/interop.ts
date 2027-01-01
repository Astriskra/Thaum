// Protocol adapters for harnesses that do not speak chat-completions.
//
//   * OpenAI Responses API (/v1/responses): Codex CLI and newer SDKs send
//     `function_call` / `function_call_output` items instead of `tool_calls`.
//   * Anthropic Messages API (/v1/messages): `tool_use` / `tool_result` blocks.
//
// Both translate *into* the internal chat shape and back out again, so the
// deterministic core never learns about protocol dialects.

import { createHash } from 'node:crypto';
import type { Decision, Opts } from './types.js';

const rid = (prefix: string, seed?: string): string => {
  const digest = createHash('sha256').update(seed ?? prefix).digest('hex').slice(0, 24);
  return `${prefix}_${digest}`;
};

function outputTokens(meta: { outTokens?: number; thinkingTokens?: number }): number {
  return (Number(meta.outTokens) || 0) + (Number(meta.thinkingTokens) || 0);
}

function allowedToolNames(choice: unknown): string[] {
  if (!choice || typeof choice !== 'object') return [];
  const c = choice as Record<string, any>;
  if (c.type !== 'allowed_tools') return [];
  const list = Array.isArray(c.tools) ? c.tools : [];
  return list
    .map((t: any) => (typeof t === 'string' ? t : t?.name || t?.function?.name || ''))
    .filter((n: unknown): n is string => typeof n === 'string' && n.length > 0);
}

/** Flatten any of the three providers' content shapes into plain text. */
function contentText(content: unknown): string {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) {
    if (content && typeof content === 'object') {
      const c = content as Record<string, unknown>;
      return String(c.text ?? c.content ?? '');
    }
    return '';
  }
  return content
    .map((part: unknown) => {
      if (typeof part === 'string') return part;
      if (!part || typeof part !== 'object') return '';
      const p = part as Record<string, unknown>;
      return String(p.text ?? p.content ?? p.output_text ?? p.refusal ?? '');
    })
    .filter(Boolean)
    .join('\n');
}

/* ------------------------------ OpenAI Responses --------------------------- */

function responsesTools(tools: unknown): any[] {
  const out: any[] = [];
  for (const t of Array.isArray(tools) ? tools : []) {
    if (!t || typeof t !== 'object') continue;
    const raw = t as Record<string, any>;
    if (raw.type === 'custom' || raw.type === 'apply_patch') {
      const name = String(raw.name || (raw.type === 'apply_patch' ? 'apply_patch' : ''));
      if (!name) continue;
      out.push({
        type: 'function',
        function: {
          name,
          description: raw.description ?? 'Freeform tool: send the raw tool input as a single string.',
          parameters: {
            type: 'object',
            properties: { input: { type: 'string' } },
            required: ['input'],
          },
        },
      });
      continue;
    }
    if (raw.type && raw.type !== 'function') continue;
    const fn = raw.function && typeof raw.function === 'object' ? raw.function : raw;
    const name = String(fn.name ?? raw.name ?? '');
    if (!name) continue;
    out.push({
      type: 'function',
      function: {
        name,
        description: fn.description ?? raw.description,
        parameters: fn.parameters || raw.parameters || { type: 'object', properties: {} },
      },
    });
  }
  return out;
}

function customToolNames(tools: unknown): Set<string> {
  const names = new Set<string>();
  for (const t of Array.isArray(tools) ? tools : []) {
    if (!t || typeof t !== 'object') continue;
    const raw = t as Record<string, any>;
    if (raw.type === 'custom' || raw.type === 'apply_patch') {
      const name = String(raw.name || (raw.type === 'apply_patch' ? 'apply_patch' : ''));
      if (name) names.add(name);
    }
  }
  return names;
}

function toolRawInput(args: unknown): string {
  if (args && typeof args === 'object') {
    const obj = args as Record<string, unknown>;
    for (const key of ['input', 'patchText', 'patch_text', 'patch', 'diff']) {
      if (typeof obj[key] === 'string') return obj[key] as string;
    }
  }
  return typeof args === 'string' ? args : JSON.stringify(args ?? {});
}

export function responsesToolChoice(choice: unknown): unknown {
  if (!choice || typeof choice === 'string') return choice;
  const c = choice as Record<string, any>;
  if (c.type === 'function' || c.type === 'custom') {
    return { type: 'function', function: { name: c.name || c.function?.name } };
  }
  if (c.type === 'apply_patch') {
    return { type: 'function', function: { name: c.name || 'apply_patch' } };
  }
  if (c.type === 'allowed_tools') {
    const names = allowedToolNames(c);
    if (names.length === 1) return { type: 'function', function: { name: names[0] } };
    return names.length ? 'auto' : 'none';
  }
  if (c.type === 'auto') return 'auto';
  if (c.type === 'none') return 'none';
  if (c.type === 'required') return 'required';
  return undefined;
}

/** Responses request -> chat-completions request. */
export function responsesToChat(body: Record<string, any> = {}) {
  const messages: any[] = [];
  if (body.instructions) messages.push({ role: 'system', content: String(body.instructions) });

  const input = body.input;
  if (typeof input === 'string') {
    messages.push({ role: 'user', content: input });
  } else if (Array.isArray(input)) {
    for (const item of input) {
      if (!item) continue;
      if (typeof item === 'string') { messages.push({ role: 'user', content: item }); continue; }
      if (item.type === 'function_call' || item.type === 'custom_tool_call') {
        const isCustom = item.type === 'custom_tool_call';
        const rawInput = isCustom ? toolRawInput(item.input ?? item.arguments) : null;
        const args = isCustom
          ? JSON.stringify({ input: rawInput })
          : (typeof item.arguments === 'string' ? item.arguments : JSON.stringify(item.arguments ?? {}));
        messages.push({
          role: 'assistant',
          content: null,
          tool_calls: [{ id: item.call_id || item.id, type: 'function', function: { name: item.name, arguments: args } }],
        });
        continue;
      }
      if (item.type === 'function_call_output' || item.type === 'custom_tool_call_output') {
        messages.push({
          role: 'tool',
          tool_call_id: item.call_id || item.id,
          content: typeof item.output === 'string' ? item.output : contentText(item.output) || JSON.stringify(item.output ?? ''),
          ...(item.is_error ? { is_error: true } : {}),
        });
        continue;
      }
      if (item.type === 'local_shell_call') {
        const action = item.action && typeof item.action === 'object' ? item.action : {};
        const args: Record<string, unknown> = {};
        if (action.command !== undefined) args.command = action.command;
        if (action.working_directory !== undefined) args.workdir = action.working_directory;
        if (action.timeout_ms !== undefined) args.timeout_ms = action.timeout_ms;
        messages.push({
          role: 'assistant',
          content: null,
          tool_calls: [{
            id: item.call_id || item.id,
            type: 'function',
            function: { name: 'shell', arguments: JSON.stringify(args) },
          }],
        });
        continue;
      }
      if (item.type === 'local_shell_call_output') {
        messages.push({
          role: 'tool',
          tool_call_id: item.call_id || item.id,
          content: typeof item.output === 'string' ? item.output : contentText(item.output) || JSON.stringify(item.output ?? ''),
        });
        continue;
      }
      if (item.type === 'apply_patch_call') {
        const input = toolRawInput(item.input ?? item.patch ?? item.arguments ?? '');
        messages.push({
          role: 'assistant',
          content: null,
          tool_calls: [{
            id: item.call_id || item.id,
            type: 'function',
            function: { name: 'apply_patch', arguments: JSON.stringify({ input }) },
          }],
        });
        continue;
      }
      if (item.type === 'apply_patch_call_output') {
        messages.push({
          role: 'tool',
          tool_call_id: item.call_id || item.id,
          content: typeof item.output === 'string' ? item.output : contentText(item.output) || JSON.stringify(item.output ?? ''),
        });
        continue;
      }
      if (item.type === 'reasoning' || item.type === 'item_reference' || item.type === 'compaction'
        || item.type === 'web_search_call' || item.type === 'image_generation_call') continue;
      if (item.role || item.type === 'message') {
        let role = item.role === 'developer' ? 'system' : (item.role || 'user');
        const content = contentText(item.content);
        if (role === 'user' && /^\s*<environment_context>[\s\S]*<\/environment_context>/i.test(content)) {
          role = 'system';
        }
        messages.push({ role, content });
      }
    }
  }

  const allowed = allowedToolNames(body.tool_choice);
  let tools = responsesTools(body.tools);
  if (allowed.length) {
    const set = new Set(allowed);
    tools = tools.filter((t: any) => set.has(String(t?.function?.name ?? '')));
  }

  return {
    model: body.model,
    messages,
    tools,
    tool_choice: responsesToolChoice(body.tool_choice),
    parallel_tool_calls: body.parallel_tool_calls,
    stream: body.stream,
    stream_options: body.stream ? { include_usage: Boolean(body.stream_options?.include_usage) } : undefined,
  };
}

/** Internal result -> Responses API response object. */
export function chatToResponses(result: Decision, body: Record<string, any> = {}, cfg: Opts = {}): Record<string, any> {
  const created = Math.floor(Date.now() / 1000);
  const model = body.model || cfg.modelId || 'symbolic-edit';
  const output: any[] = [];
  // A reasoning item comes before the answer: it is the summary of how the
  // engine got there, which is the shape a Responses client renders as thinking.
  const thinking = typeof result.thinking === 'string' ? result.thinking : '';
  if (thinking) {
    output.push({
      type: 'reasoning',
      id: rid('rs', JSON.stringify({ model, text: thinking })),
      status: 'completed',
      summary: [{ type: 'summary_text', text: thinking }],
    });
  }
  if (result.mode === 'tools') {
    const customNames = customToolNames(body.tools);
    result.toolCalls.forEach((tc, i) => {
      if (customNames.has(tc.name)) {
        const input = toolRawInput(tc.args);
        output.push({
          type: 'custom_tool_call',
          id: rid('ctc', JSON.stringify({ model, i, name: tc.name, input })),
          call_id: tc.id,
          name: tc.name,
          input,
          status: 'completed',
        });
        return;
      }
      output.push({
        type: 'function_call',
        id: rid('fc', JSON.stringify({ model, i, name: tc.name, args: tc.args })),
        call_id: tc.id,
        name: tc.name,
        arguments: JSON.stringify(tc.args),
        status: 'completed',
      });
    });
  } else {
    output.push({
      type: 'message',
      id: rid('msg', JSON.stringify({ model, text: result.text })),
      status: 'completed',
      role: 'assistant',
      content: [{ type: 'output_text', text: result.text, annotations: [] }],
    });
  }

  const outTokens = outputTokens(result.meta as { outTokens?: number; thinkingTokens?: number });
  return {
    id: rid('resp', JSON.stringify({ model, output, text: result.text })),
    object: 'response',
    created_at: created,
    status: 'completed',
    error: null,
    incomplete_details: null,
    instructions: body.instructions ?? null,
    max_output_tokens: body.max_output_tokens ?? null,
    model,
    output,
    output_text: result.mode === 'tools' ? '' : result.text,
    parallel_tool_calls: body.parallel_tool_calls ?? true,
    previous_response_id: body.previous_response_id ?? null,
    reasoning: { effort: result.meta.variant ?? null, summary: thinking ? 'auto' : null },
    store: body.store ?? true,
    temperature: body.temperature ?? 1,
    text: { format: { type: 'text' } },
    tool_choice: body.tool_choice ?? 'auto',
    tools: body.tools ?? [],
    top_p: body.top_p ?? 1,
    truncation: body.truncation ?? 'disabled',
    usage: {
      input_tokens: result.meta.inTokens,
      input_tokens_details: { cached_tokens: Number(result.meta.cachedTokens) || 0 },
      output_tokens: outTokens,
      output_tokens_details: { reasoning_tokens: Number(result.meta.thinkingTokens) || 0 },
      total_tokens: result.meta.inTokens + outTokens,
    },
    user: body.user ?? null,
    metadata: body.metadata ?? {},
  };
}

/** Named SSE events for a streaming Responses call. */
export function responsesSseFrames(response: Record<string, any>) {
  const frames: any[] = [
    ['response.created', { type: 'response.created', response: { ...response, status: 'in_progress', output: [] } }],
  ];
  response.output.forEach((item: any, index: number) => {
    const isCustom = item.type === 'custom_tool_call';
    const addedItem = isCustom
      ? { ...item, input: '', status: 'in_progress' }
      : item;
    frames.push(['response.output_item.added', { type: 'response.output_item.added', output_index: index, item: addedItem }]);
    if (item.type === 'reasoning') {
      const text = String(item.summary?.[0]?.text ?? '');
      frames.push(['response.reasoning_summary_text.delta', {
        type: 'response.reasoning_summary_text.delta',
        item_id: item.id,
        output_index: index,
        summary_index: 0,
        delta: text,
      }]);
      frames.push(['response.reasoning_summary_text.done', {
        type: 'response.reasoning_summary_text.done',
        item_id: item.id,
        output_index: index,
        summary_index: 0,
        text,
      }]);
    } else if (isCustom) {
      const input = String(item.input ?? '');
      const chunks = input.length > 256 ? input.match(/[\s\S]{1,256}/g) || [input] : [input];
      for (const delta of chunks) {
        frames.push(['response.custom_tool_call_input.delta', {
          type: 'response.custom_tool_call_input.delta',
          item_id: item.id,
          output_index: index,
          call_id: item.call_id,
          delta,
        }]);
      }
      frames.push(['response.custom_tool_call_input.done', {
        type: 'response.custom_tool_call_input.done',
        item_id: item.id,
        output_index: index,
        call_id: item.call_id,
        input,
      }]);
    }
    frames.push(['response.output_item.done', { type: 'response.output_item.done', output_index: index, item }]);
  });
  frames.push(['response.completed', { type: 'response.completed', response }]);
  return frames;
}

/* ------------------------------- Anthropic Messages ------------------------ */

/** Anthropic request -> chat-completions request. */
export function anthropicToChat(body: Record<string, any> = {}) {
  const messages: any[] = [];
  if (body.system) {
    const sys = typeof body.system === 'string' ? body.system : contentText(body.system);
    if (sys) messages.push({ role: 'system', content: sys });
  }

  for (const m of Array.isArray(body.messages) ? body.messages : []) {
    if (!m) continue;
    if (typeof m.content === 'string') {
      messages.push({ role: m.role, content: m.content });
      continue;
    }
    const blocks = Array.isArray(m.content) ? m.content : [];
    const texts = [];
    const toolCalls = [];
    for (const b of blocks) {
      if (!b) continue;
      if (b.type === 'text') {
        texts.push(String(b.text ?? ''));
      } else if (b.type === 'tool_use') {
        toolCalls.push({
          id: b.id,
          type: 'function',
          function: { name: b.name, arguments: JSON.stringify(b.input ?? {}) },
        });
      } else if (b.type === 'tool_result') {
        const out = typeof b.content === 'string' ? b.content : contentText(b.content);
        messages.push({
          role: 'tool',
          tool_call_id: b.tool_use_id,
          content: out,
          ...(b.is_error ? { is_error: true } : {}),
        });
      }
    }
    if (m.role === 'assistant') {
      const msg: Record<string, any> = { role: 'assistant', content: texts.length ? texts.join('\n') : null };
      if (toolCalls.length) msg.tool_calls = toolCalls;
      messages.push(msg);
    } else if (texts.length) {
      messages.push({ role: 'user', content: texts.join('\n') });
    }
  }

  const tools = (Array.isArray(body.tools) ? body.tools : [])
    .filter((t) => t && t.name)
    .map((t) => ({
      type: 'function',
      function: { name: t.name, description: t.description, parameters: t.input_schema || t.parameters || {} },
    }));

  let toolChoice = body.tool_choice;
  if (toolChoice && typeof toolChoice === 'object') {
    if (toolChoice.type === 'any') toolChoice = 'required';
    else if (toolChoice.type === 'tool') toolChoice = { type: 'function', function: { name: toolChoice.name } };
    else toolChoice = toolChoice.type;
  }

  return {
    model: body.model,
    messages,
    tools,
    tool_choice: toolChoice,
    max_tokens: body.max_tokens,
    stream: body.stream,
  };
}

/** Internal result -> Anthropic message object. */
export function chatToAnthropic(result: Decision, body: Record<string, any> = {}, cfg: Opts = {}): Record<string, any> {
  const model = body.model || cfg.modelId || 'symbolic-edit';
  const content: any[] = [];
  // Anthropic puts reasoning in its own content block before the answer. The
  // block carries no signature: this is not a signed extended-thinking turn, and
  // inventing one would be a lie about provenance.
  const thinking = typeof result.thinking === 'string' ? result.thinking : '';
  if (thinking) content.push({ type: 'thinking', thinking });
  if (result.mode === 'tools') {
    content.push(...result.toolCalls.map((tc) => ({ type: 'tool_use', id: tc.id, name: tc.name, input: tc.args })));
  } else {
    content.push({ type: 'text', text: result.text });
  }
  const usage = {
    // Anthropic excludes cache reads from input_tokens and reports them in
    // cache_read_input_tokens, so the sum stays equal to our prompt count.
    input_tokens: Math.max(0, result.meta.inTokens - (Number(result.meta.cachedTokens) || 0)),
    output_tokens: outputTokens(result.meta as { outTokens?: number; thinkingTokens?: number }),
    cache_read_input_tokens: Number(result.meta.cachedTokens) || 0,
  };
  return {
    id: rid('msg', JSON.stringify({ model, content, stop_reason: result.mode === 'tools' ? 'tool_use' : 'end_turn' })),
    type: 'message',
    role: 'assistant',
    model,
    content,
    stop_reason: result.mode === 'tools' ? 'tool_use' : 'end_turn',
    stop_sequence: null,
    usage,
  };
}

/** Anthropic SSE events for one completed message. */
export function anthropicSseFrames(message: Record<string, any>) {
  const frames: any[] = [];
  frames.push(['message_start', {
    type: 'message_start',
    message: { ...message, content: [], stop_reason: null, usage: { ...message.usage, output_tokens: 0 } },
  }]);
  message.content.forEach((block: any, index: number) => {
    if (block.type === 'thinking') {
      frames.push(['content_block_start', {
        type: 'content_block_start', index, content_block: { type: 'thinking', thinking: '' },
      }]);
      frames.push(['content_block_delta', {
        type: 'content_block_delta', index, delta: { type: 'thinking_delta', thinking: block.thinking },
      }]);
    } else if (block.type === 'text') {
      frames.push(['content_block_start', { type: 'content_block_start', index, content_block: { type: 'text', text: '' } }]);
      frames.push(['content_block_delta', { type: 'content_block_delta', index, delta: { type: 'text_delta', text: block.text } }]);
    } else if (block.type === 'tool_use') {
      frames.push(['content_block_start', {
        type: 'content_block_start', index,
        content_block: { type: 'tool_use', id: block.id, name: block.name, input: {} },
      }]);
      frames.push(['content_block_delta', {
        type: 'content_block_delta', index,
        delta: { type: 'input_json_delta', partial_json: JSON.stringify(block.input ?? {}) },
      }]);
    } else {
      frames.push(['content_block_start', { type: 'content_block_start', index, content_block: block }]);
    }
    frames.push(['content_block_stop', { type: 'content_block_stop', index }]);
  });
  frames.push(['message_delta', {
    type: 'message_delta',
    delta: { stop_reason: message.stop_reason, stop_sequence: null },
    usage: { output_tokens: message.usage.output_tokens },
  }]);
  frames.push(['message_stop', { type: 'message_stop' }]);
  return frames;
}
