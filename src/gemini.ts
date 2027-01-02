// Native Gemini API adapter (/v1beta/models/{model}:generateContent).
//
// Gemini CLI and Qwen Code speak Google's generateContent shape, not chat
// completions. This translates contents/systemInstruction/functionDeclarations
// into the internal chat shape and back, including deterministic pairing of
// functionCall/functionResponse parts.

import type { Decision, Opts } from './types.js';

function partText(value: unknown): string {
  if (typeof value === 'string') return value;
  if (Array.isArray(value)) return value.map(partText).filter(Boolean).join('\n');
  if (value && typeof value === 'object') {
    const obj = value as Record<string, any>;
    if (Array.isArray(obj.parts)) return obj.parts.map((p: any) => String(p?.text ?? '')).filter(Boolean).join('\n');
    if (typeof obj.text === 'string') return obj.text;
    if (typeof obj.content === 'string') return obj.content;
  }
  return '';
}

function normalizeSchema(value: unknown): Record<string, any> {
  if (!value || typeof value !== 'object') return { type: 'object', properties: {} };
  const schema = value as Record<string, any>;
  const out: Record<string, any> = { ...schema };
  if (typeof out.type === 'string') out.type = out.type.toLowerCase();
  if (out.properties && typeof out.properties === 'object') {
    const props: Record<string, any> = {};
    for (const [key, val] of Object.entries(out.properties)) props[key] = normalizeSchema(val);
    out.properties = props;
  }
  if (out.items && typeof out.items === 'object') out.items = normalizeSchema(out.items);
  return out;
}

function geminiFunctionDeclarations(body: Record<string, any>): any[] {
  const out: any[] = [];
  for (const tool of Array.isArray(body.tools) ? body.tools : []) {
    if (!tool || typeof tool !== 'object') continue;
    const decls = Array.isArray(tool.functionDeclarations)
      ? tool.functionDeclarations
      : Array.isArray(tool.function_declarations)
        ? tool.function_declarations
        : [];
    for (const decl of decls) {
      if (!decl || typeof decl !== 'object' || !decl.name) continue;
      out.push({
        type: 'function',
        function: {
          name: String(decl.name),
          description: decl.description,
          parameters: normalizeSchema(decl.parameters ?? decl.parametersJsonSchema ?? decl.parameters_json_schema),
        },
      });
    }
  }
  return out;
}

function geminiToolChoice(body: Record<string, any>): unknown {
  const config = body.toolConfig ?? body.tool_config;
  const calling = config?.functionCallingConfig ?? config?.function_calling_config;
  const mode = String(calling?.mode ?? '').toUpperCase();
  if (mode === 'NONE') return 'none';
  if (mode === 'ANY') {
    const allowed = Array.isArray(calling?.allowedFunctionNames)
      ? calling.allowedFunctionNames
      : Array.isArray(calling?.allowed_function_names)
        ? calling.allowed_function_names
        : [];
    if (allowed.length === 1) return { type: 'function', function: { name: String(allowed[0]) } };
    return 'required';
  }
  if (mode === 'AUTO') return 'auto';
  return undefined;
}

/** Gemini generateContent request -> internal chat request. */
export function geminiToChat(body: Record<string, any> = {}, modelFromPath = '') {
  const messages: any[] = [];
  const system = body.systemInstruction ?? body.system_instruction;
  if (system) {
    const text = partText(system);
    if (text) messages.push({ role: 'system', content: text });
  }
  let callSeq = 0;
  let orphanSeq = 0;
  const pending = new Map<string, string[]>();
  const pendingIds = new Map<string, string>();
  const removePendingId = (name: string, id: string): void => {
    const list = pending.get(name);
    if (!list) return;
    const at = list.indexOf(id);
    if (at >= 0) list.splice(at, 1);
    if (list.length) pending.set(name, list);
    else pending.delete(name);
  };
  const contents = Array.isArray(body.contents) ? body.contents : [];
  for (const content of contents) {
    if (!content || typeof content !== 'object') continue;
    const role = String(content.role || 'user');
    const parts = Array.isArray(content.parts) ? content.parts : [];
    const texts: string[] = [];
    const toolCalls: any[] = [];
    const toolMessages: any[] = [];
    for (const part of parts) {
      if (!part || typeof part !== 'object') continue;
      if (typeof part.text === 'string') {
        if (part.thought === true) continue;
        texts.push(part.text);
        continue;
      }
      if (part.functionCall || part.function_call) {
        const call = part.functionCall || part.function_call;
        const name = String(call?.name ?? '');
        if (!name) continue;
        const suppliedId = typeof call?.id === 'string' && call.id ? call.id : '';
        const id = suppliedId || `gemini_call_${callSeq}`;
        if (!suppliedId) callSeq += 1;
        const list = pending.get(name) || [];
        list.push(id);
        pending.set(name, list);
        pendingIds.set(id, name);
        toolCalls.push({
          id,
          type: 'function',
          function: { name, arguments: JSON.stringify(call?.args ?? {}) },
        });
        continue;
      }
      if (part.functionResponse || part.function_response) {
        const response = part.functionResponse || part.function_response;
        const name = String(response?.name ?? '');
        const responseId = typeof response?.id === 'string' && response.id ? response.id : '';
        let id: string;
        if (responseId && pendingIds.has(responseId)) {
          id = responseId;
          pendingIds.delete(responseId);
          removePendingId(name, id);
        } else {
          const list = pending.get(name) || [];
          const shifted = list.shift();
          if (list.length) pending.set(name, list);
          else pending.delete(name);
          if (shifted) {
            id = shifted;
            pendingIds.delete(id);
          } else {
            id = `gemini_orphan_${orphanSeq}`;
            orphanSeq += 1;
          }
        }
        const payload = response?.response;
        let text = '';
        if (payload && typeof payload === 'object') {
          const obj = payload as Record<string, any>;
          if (typeof obj.output === 'string') text = obj.output;
          else if (typeof obj.content === 'string') text = obj.content;
          else text = JSON.stringify(payload);
        } else if (payload !== undefined) text = String(payload);
        toolMessages.push({ role: 'tool', tool_call_id: id, content: text });
      }
    }
    if (role === 'model') {
      const msg: Record<string, any> = { role: 'assistant', content: texts.length ? texts.join('\n') : null };
      if (toolCalls.length) msg.tool_calls = toolCalls;
      if (msg.content !== null || msg.tool_calls) messages.push(msg);
    } else {
      if (toolMessages.length) messages.push(...toolMessages);
      if (texts.length) messages.push({ role: 'user', content: texts.join('\n') });
    }
  }
  const model = String(body.model || modelFromPath || 'gemini-2.5-pro').replace(/^models\//, '');
  return {
    model,
    messages,
    tools: geminiFunctionDeclarations(body),
    tool_choice: geminiToolChoice(body),
    stream: body.stream,
  };
}

/** Internal result -> Gemini GenerateContentResponse. */
export function chatToGemini(result: Decision, body: Record<string, any> = {}, cfg: Opts = {}, modelFromPath = ''): Record<string, any> {
  const model = String(body.model || modelFromPath || cfg.modelId || 'gemini-2.5-pro').replace(/^models\//, '');
  const parts: any[] = [];
  if (typeof result.thinking === 'string' && result.thinking) {
    parts.push({ text: result.thinking, thought: true });
  }
  if (result.mode === 'tools') {
    for (const tc of result.toolCalls) parts.push({ functionCall: { name: tc.name, args: tc.args } });
  } else {
    parts.push({ text: result.text });
  }
  const outTokens = (Number(result.meta.outTokens) || 0) + (Number(result.meta.thinkingTokens) || 0);
  const inTokens = Number(result.meta.inTokens) || 0;
  return {
    candidates: [{
      content: { role: 'model', parts },
      finishReason: 'STOP',
      index: 0,
    }],
    usageMetadata: {
      promptTokenCount: inTokens,
      candidatesTokenCount: outTokens,
      totalTokenCount: inTokens + outTokens,
    },
    modelVersion: model,
  };
}

/** Incremental chunks for streamGenerateContent?alt=sse. */
export function geminiSseChunks(response: Record<string, any>): any[] {
  const parts: any[] = response?.candidates?.[0]?.content?.parts ?? [];
  if (!parts.length) return [response];
  const chunks: any[] = [];
  parts.forEach((part, index) => {
    const last = index === parts.length - 1;
    const chunk: Record<string, any> = {
      candidates: [{
        content: { role: 'model', parts: [part] },
        index: 0,
        ...(last ? { finishReason: 'STOP' } : {}),
      }],
      modelVersion: response.modelVersion,
      ...(last && response.usageMetadata ? { usageMetadata: response.usageMetadata } : {}),
    };
    chunks.push(chunk);
  });
  return chunks;
}
