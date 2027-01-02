// Zero-dependency runtime configuration.
// Every knob is an env var so the service can be dropped into any harness host.
// A `thaum.json` in the working directory (or SYMBOLIC_CONFIG) can override any
// of them, so per-project settings do not have to be exported in a shell.
import { readFileSync, existsSync } from 'node:fs';
import { resolve, relative, isAbsolute } from 'node:path';
import type { Opts } from './types.js';
import { writeLog } from './voice.js';

const env = process.env;

function bool(value: unknown, fallback = false): boolean {
  if (value === undefined || value === null || value === '') return fallback;
  return /^(1|true|yes|on)$/i.test(String(value));
}

function num(value: unknown, fallback: number): number {
  if (value === undefined || value === null || value === '') return fallback;
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

/** Read a JSON config file, returning {} for a missing or malformed file. */
export function loadConfigFile(file: unknown): Record<string, any> {
  if (!file) return {};
  try {
    if (!existsSync(String(file))) return {};
    const raw = readFileSync(String(file), 'utf8');
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch (err) {
    if (env.SYMBOLIC_LOG !== '0') {
      writeLog('warn', `I couldn't read the config file ${file} and will use the defaults (${(err as Error).message}). Check that it is valid JSON, or delete/fix it and restart.`);
    }
    return {};
  }
}

const CONFIG_FILE = env.SYMBOLIC_CONFIG || resolve(process.cwd(), 'thaum.json');
const file = loadConfigFile(CONFIG_FILE);

/** env wins over thaum.json, which wins over the built-in default. */
type ConfigOrigin = 'env' | 'file' | 'default';

function configKey(key: string): string {
  return key.replace(/^SYMBOLIC_/, '').toLowerCase().replace(/_([a-z])/g, (_: string, c: string) => c.toUpperCase());
}

function originOf(key: string): ConfigOrigin {
  if (env[key] !== undefined && String(env[key]).trim() !== '') return 'env';
  const camel = configKey(key);
  if (file[camel] !== undefined && file[camel] !== null) return 'file';
  return 'default';
}

/** Origin of a configuration key (accepts camelCase or SYMBOLIC_* spelling). */
export function configOrigin(key: string): ConfigOrigin {
  const envKey = /^SYMBOLIC_/.test(key)
    ? key
    : `SYMBOLIC_${key.replace(/[A-Z]/g, (c) => `_${c}`).toUpperCase()}`;
  return originOf(envKey);
}

function pick<T>(key: string, fallback: T): T {
  if (env[key] !== undefined && env[key] !== '') return env[key] as unknown as T;
  const camel = configKey(key);
  if (file[camel] !== undefined) return file[camel] as T;
  return fallback;
}

// SYMBOLIC_BLOCK_DANGEROUS_SHELL=0 is the legacy way to turn shell policy off.
//
// The value is lower-cased and padded-free before validation: matching was
// case-sensitive, so `SYMBOLIC_SHELL_POLICY=BALANCED` silently became the
// fallback — and the fallback was `allowed[0]` ('strict'), not the documented
// default ('balanced'), i.e. the setting got *stricter* than anything asked for.
const SHELL_POLICY = !bool(pick('SYMBOLIC_BLOCK_DANGEROUS_SHELL', true), true)
  ? 'off'
  : String(pick('SYMBOLIC_SHELL_POLICY', 'balanced')).trim().toLowerCase();

export const config: Opts = {
  host: pick('SYMBOLIC_HOST', '127.0.0.1'),
  // The default bind port. A serve command that finds it busy falls back to
  // 8787 and then a random private port; see src/ports.ts.
  port: num(pick('SYMBOLIC_PORT', 44088), 44088),
  apiKey: String(pick('SYMBOLIC_API_KEY', '')),
  modelId: pick('SYMBOLIC_MODEL_ID', 'symbolic-edit'),
  maxBody: num(pick('SYMBOLIC_MAX_BODY', 4 * 1024 * 1024), 4 * 1024 * 1024),
  log: bool(pick('SYMBOLIC_LOG', true), true),
  logFormat: pick('SYMBOLIC_LOG_FORMAT', 'text'),
  // auto | patch | edit | bash -> how to render file changes into tool calls
  prefer: pick('SYMBOLIC_PREFER', 'auto'),
  // Some opencode builds require a read of a file before edit/write.
  // When enabled the service emits a read turn first, then the edits.
  preflightRead: bool(pick('SYMBOLIC_PREFLIGHT_READ', false), false),
  // After tool results, read the touched files back and confirm the patch landed.
  verify: bool(pick('SYMBOLIC_VERIFY', false), false),
  // Before and after a successful edit, run the project's test command;
  // if a passing baseline turns into a failing post-edit test, revert the edit.
  testAfterEdit: bool(pick('SYMBOLIC_TEST_AFTER_EDIT', false), false),
  // Explicit test command override (empty = detect from the project).
  testCommand: String(pick('SYMBOLIC_TEST_COMMAND', '')),
  defaultPath: pick('SYMBOLIC_DEFAULT_PATH', ''),
  // Repository root. When set, absolute paths inside it are rewritten to
  // relative paths instead of being rejected.
  root: pick('SYMBOLIC_ROOT', ''),
  // Explicit override for file-role exclusion (logs/generated artifacts).
  allowGenerated: bool(pick('SYMBOLIC_ALLOW_GENERATED', ''), false),
  keepTrailingWs: bool(pick('SYMBOLIC_KEEP_TRAILING_WS', false), false),
  stats: bool(pick('SYMBOLIC_STATS', true), true),
  statsFile: pick('SYMBOLIC_STATS_FILE', ''),
  cacheSize: num(pick('SYMBOLIC_CACHE_SIZE', 64), 64),
  // Refuse (not just warn about) writes to sensitive paths.
  blockSensitive: bool(pick('SYMBOLIC_BLOCK_SENSITIVE', false), false),
  // Scan added lines for credential-shaped strings.
  scanSecrets: bool(pick('SYMBOLIC_SCAN_SECRETS', true), true),
  // Refuse (not just warn about) diffs that would add a credential.
  blockSecrets: bool(pick('SYMBOLIC_BLOCK_SECRETS', false), false),
  // Cap the number of tool calls in one response; extra work collapses into one patch.
  maxCalls: num(pick('SYMBOLIC_MAX_CALLS', 0), 0),
  // Allow python3-based shell fallbacks in addition to the Node driver.
  shellFallback: bool(pick('SYMBOLIC_SHELL_FALLBACK', true), true),
  // node | python3 -> preferred shell fallback driver.
  shellDriver: pick('SYMBOLIC_SHELL_DRIVER', 'node'),
  // Refuse shell commands that match a destructive pattern (legacy alias: 0 = off).
  blockDangerousShell: bool(pick('SYMBOLIC_BLOCK_DANGEROUS_SHELL', true), true),
  // strict | balanced | off -> how unknown effects are treated.
  shellPolicy: SHELL_POLICY,
  // Allow network-touching shell commands.
  shellAllowNetwork: bool(pick('SYMBOLIC_SHELL_ALLOW_NETWORK', false), false),
  // Allow shell commands that write files inside the root.
  shellAllowWrites: bool(pick('SYMBOLIC_SHELL_ALLOW_WRITES', false), false),
  // Allow shell commands that delete files inside the root.
  shellAllowDeletes: bool(pick('SYMBOLIC_SHELL_ALLOW_DELETES', false), false),
  // Runners whose scripts may be opaque (comma-separated executables).
  shellOpaqueAllow: String(pick('SYMBOLIC_SHELL_OPAQUE_ALLOW', '')),
  // Comma-separated command prefixes; when set, only these may run.
  shellAllowlist: String(pick('SYMBOLIC_SHELL_ALLOWLIST', '')),
  // Opt-in fuzzy (token-level) re-anchoring; always warns when used.
  fuzzyReanchor: bool(pick('SYMBOLIC_REANCHOR_FUZZY', false), false),
  // Locate a pasted hunk that carries no path by searching the repository.
  // The walk is bounded by counts (never a timer) so it stays deterministic.
  repoSearch: bool(pick('SYMBOLIC_REPO_SEARCH', true), true),
  repoSearchMaxFiles: num(pick('SYMBOLIC_REPO_SEARCH_MAX_FILES', 2000), 2000),
  repoSearchMaxFileBytes: num(pick('SYMBOLIC_REPO_SEARCH_MAX_FILE_BYTES', 512 * 1024), 512 * 1024),
  repoSearchMaxBytes: num(pick('SYMBOLIC_REPO_SEARCH_MAX_BYTES', 32 * 1024 * 1024), 32 * 1024 * 1024),
  repoSearchMaxDepth: num(pick('SYMBOLIC_REPO_SEARCH_MAX_DEPTH', 16), 16),
  // Comma-separated extra directory names the walk skips.
  repoSearchSkipDirs: String(pick('SYMBOLIC_REPO_SEARCH_SKIP_DIRS', '')),
  // How many places one question may offer before it asks for a narrower scope.
  repoSearchMaxOptions: num(pick('SYMBOLIC_REPO_SEARCH_MAX_OPTIONS', 12), 12),
  // `replace all` over more files than this asks for confirmation first (0 = never ask).
  replaceAllConfirmAbove: num(pick('SYMBOLIC_REPLACE_ALL_CONFIRM_ABOVE', 10), 10),
  // Effort dial, overridable per request (body.variant / X-Symbolic-Variant /
  // `model#variant`). High adds the expensive passes; low keeps everything else.
  variant: String(pick('SYMBOLIC_VARIANT', 'medium')),
  // The context budget this model advertises, in tokens. opencode reads
  // `limit.context` from its own catalog for provider models; for a custom
  // provider the number is ours to state, so it is stated here and in
  // GET /v1/models.
  contextWindow: num(pick('SYMBOLIC_CONTEXT_WINDOW', 120115099), 120115099),
  // Whether that number was actually chosen (env var, thaum.json, or a header)
  // rather than inherited from the default above. Context reports use it so a
  // fallback budget is never reported as if the user had picked it.
  contextWindowExplicit: originOf('SYMBOLIC_CONTEXT_WINDOW') !== 'default',
  // The provider's own advertised input budget, when a harness tells us about
  // it. Zero means "not advertised" and leaves the config/default in charge.
  advertisedContext: num(pick('SYMBOLIC_ADVERTISED_CONTEXT', 0), 0),
  maxOutput: num(pick('SYMBOLIC_MAX_OUTPUT', 8192), 8192),
  // Bounded local session memory (what the engine concluded, for undo/recall).
  memory: bool(pick('SYMBOLIC_MEMORY', true), true),
  // Where the applied-patch ring is persisted (defaults to .thaum/history.json).
  historyFile: pick('SYMBOLIC_HISTORY_FILE', ''),
  // PID file for `thaum start`; empty means .thaum/serve.json
  pidFile: pick('SYMBOLIC_PID_FILE', ''),
  // stdout/stderr of the detached server; empty means .thaum/serve.log
  logFile: pick('SYMBOLIC_LOG_FILE', ''),
  journalDir: pick('SYMBOLIC_JOURNAL_DIR', ''),
  journalSegmentRows: num(pick('SYMBOLIC_JOURNAL_SEGMENT_ROWS', 500), 500),
  // Token accounting: cl100k_base (default) | off (chars/4 estimate).
  tokenizer: String(pick('SYMBOLIC_TOKENIZER', 'cl100k_base')),
  // Where the apply journal and backups live.
  // Declarative per-project normalization rules.
  rules: Array.isArray(file.rules) ? file.rules : [],
  // Emission costs for noisy-channel alignment (indentation/whitespace/token/
  // comment/gap/substitute). Learned offline and signed, or configured here.
  alignmentCosts: file.alignmentCosts && typeof file.alignmentCosts === 'object'
    ? file.alignmentCosts
    : (file.anchorCosts && typeof file.anchorCosts === 'object' ? file.anchorCosts : {}),
  // Optional content-addressed learned ranker artifact (fixed integer weights).
  // It may only reorder advisory candidates; the modelSha pin makes artifact
  // changes diagnosable and fail closed.
  rankerArtifact: (() => {
    const envRaw = env.SYMBOLIC_RANKER_ARTIFACT;
    if (envRaw) {
      try { return JSON.parse(envRaw); } catch { return { invalid: 'SYMBOLIC_RANKER_ARTIFACT is not valid JSON' }; }
    }
    return file.rankerArtifact;
  })(),
  rankerModelSha: String(pick('SYMBOLIC_RANKER_MODEL_SHA', '')),
  // Language profile: auto | off | js | py | go | rs | ...
  lang: String(pick('SYMBOLIC_LANG', 'auto')),
  // Extension -> profile overrides from thaum.json.
  languages: file.languages && typeof file.languages === 'object' ? file.languages : {},
  // Encrypted credential vault (secrets are never stored as plaintext config).
  vaultFile: String(pick('SYMBOLIC_VAULT_FILE', '')),
  vaultKeyFile: String(pick('SYMBOLIC_VAULT_KEY_FILE', '')),
  vaultPassphraseEnv: String(pick('SYMBOLIC_VAULT_PASSPHRASE_ENV', 'SYMBOLIC_VAULT_PASSPHRASE')),
  // Reply language: en (default) or zhcn. User prose in Chinese also selects
  // Chinese even when this is en; diffs/logs never count as Chinese input.
  i18n: String(pick('SYMBOLIC_I18N', 'en')),
  configFile: CONFIG_FILE,
};

const ENUMS = {
  prefer: ['auto', 'patch', 'edit', 'bash'],
  logFormat: ['text', 'json'],
  shellDriver: ['node', 'python3'],
  shellPolicy: ['strict', 'balanced', 'off'],
  tokenizer: ['cl100k_base', 'off'],
};

const KNOWN_KEYS = new Set([
  'host', 'port', 'apiKey', 'modelId', 'maxBody', 'log', 'logFormat', 'prefer',
  'preflightRead', 'verify', 'testAfterEdit', 'testCommand', 'allowRequestCapabilities', 'allowRequestTestCommand', 'defaultPath', 'root', 'keepTrailingWs', 'stats',
  'statsFile', 'cacheSize', 'blockSensitive', 'scanSecrets', 'blockSecrets',
  'maxCalls', 'shellFallback', 'shellDriver', 'blockDangerousShell',
  'shellPolicy', 'shellAllowNetwork', 'shellAllowWrites', 'shellAllowDeletes',
  'shellOpaqueAllow', 'shellAllowlist', 'fuzzyReanchor', 'historyFile',
  'repoSearch', 'repoSearchMaxFiles', 'repoSearchMaxFileBytes', 'repoSearchMaxBytes',
  'repoSearchMaxDepth', 'repoSearchSkipDirs', 'repoSearchMaxOptions',
  'replaceAllConfirmAbove', 'variant', 'contextWindow', 'contextWindowExplicit',
  'advertisedContext', 'maxOutput', 'memory',
  'pidFile', 'logFile',
  'journalDir', 'journalSegmentRows', 'tokenizer', 'rules', 'lang', 'languages',
  'alignmentCosts', 'anchorCosts', 'rankerArtifact', 'rankerModelSha',
  'vaultFile', 'vaultKeyFile', 'vaultPassphraseEnv', 'i18n',
]);

const QUIET = !bool(pick('SYMBOLIC_LOG', true), true);

for (const key of Object.keys(file)) {
  if (!KNOWN_KEYS.has(key) && !QUIET) {
    writeLog('note', `I don't recognize the config key "${key}" in ${CONFIG_FILE}, so I left it alone. Check the spelling if you meant to set something.`);
  }
}
/**
 * The documented default for each enum, which is not always `allowed[0]`:
 * `shellPolicy` lists 'strict' first for validation order but defaults to
 * 'balanced'. Falling back to the first allowed value changed behaviour instead
 * of restoring the default.
 */
const ENUM_DEFAULTS: Record<string, string> = {
  prefer: 'auto',
  logFormat: 'text',
  shellDriver: 'node',
  shellPolicy: 'balanced',
  tokenizer: 'cl100k_base',
};

for (const [key, allowed] of Object.entries(ENUMS)) {
  const current = String(config[key] ?? '').trim().toLowerCase();
  if (allowed.includes(current)) { config[key] = current; continue; }
  const fallback = ENUM_DEFAULTS[key] ?? allowed[0];
  if (!QUIET) writeLog('warn', `The setting ${key} is "${String(config[key] ?? '')}", which isn't one of ${allowed.join(', ')}; I'll use "${fallback}" instead.`);
  config[key] = fallback;
}

/** Declarative numeric constraints; invalid values reset to the documented default. */
export const NUMERIC_CONFIG_SCHEMA: ReadonlyArray<{
  key: string; env: string; fallback: number; min: number; max: number; integer: boolean;
}> = [
  { key: 'port', env: 'SYMBOLIC_PORT', fallback: 44088, min: 1, max: 65535, integer: true },
  { key: 'maxBody', env: 'SYMBOLIC_MAX_BODY', fallback: 4 * 1024 * 1024, min: 1, max: Number.MAX_SAFE_INTEGER, integer: true },
  { key: 'cacheSize', env: 'SYMBOLIC_CACHE_SIZE', fallback: 64, min: 0, max: 100000, integer: true },
  { key: 'maxCalls', env: 'SYMBOLIC_MAX_CALLS', fallback: 0, min: 0, max: 10000, integer: true },
  { key: 'repoSearchMaxFiles', env: 'SYMBOLIC_REPO_SEARCH_MAX_FILES', fallback: 2000, min: 1, max: 100000, integer: true },
  { key: 'repoSearchMaxFileBytes', env: 'SYMBOLIC_REPO_SEARCH_MAX_FILE_BYTES', fallback: 512 * 1024, min: 1, max: Number.MAX_SAFE_INTEGER, integer: true },
  { key: 'repoSearchMaxBytes', env: 'SYMBOLIC_REPO_SEARCH_MAX_BYTES', fallback: 32 * 1024 * 1024, min: 1, max: Number.MAX_SAFE_INTEGER, integer: true },
  { key: 'repoSearchMaxDepth', env: 'SYMBOLIC_REPO_SEARCH_MAX_DEPTH', fallback: 16, min: 0, max: 1024, integer: true },
  { key: 'repoSearchMaxOptions', env: 'SYMBOLIC_REPO_SEARCH_MAX_OPTIONS', fallback: 12, min: 1, max: 10000, integer: true },
  { key: 'replaceAllConfirmAbove', env: 'SYMBOLIC_REPLACE_ALL_CONFIRM_ABOVE', fallback: 10, min: 0, max: 100000, integer: true },
  { key: 'contextWindow', env: 'SYMBOLIC_CONTEXT_WINDOW', fallback: 120115099, min: 1, max: Number.MAX_SAFE_INTEGER, integer: true },
  { key: 'advertisedContext', env: 'SYMBOLIC_ADVERTISED_CONTEXT', fallback: 0, min: 0, max: Number.MAX_SAFE_INTEGER, integer: true },
  { key: 'maxOutput', env: 'SYMBOLIC_MAX_OUTPUT', fallback: 8192, min: 1, max: Number.MAX_SAFE_INTEGER, integer: true },
  { key: 'journalSegmentRows', env: 'SYMBOLIC_JOURNAL_SEGMENT_ROWS', fallback: 500, min: 1, max: 100000, integer: true },
];

for (const field of NUMERIC_CONFIG_SCHEMA) {
  const current = Number((config as unknown as Record<string, unknown>)[field.key]);
  const valid = Number.isFinite(current) && current >= field.min && current <= field.max
    && (!field.integer || Number.isInteger(current));
  if (valid) continue;
  if (!QUIET) writeLog('warn', `The setting ${field.key} is invalid; I'll use ${field.fallback} instead.`);
  (config as unknown as Record<string, unknown>)[field.key] = field.fallback;
  if (field.key === 'contextWindow') config.contextWindowExplicit = false;
}

export const MODELS = [
  { id: 'symbolic-edit', name: 'Symbolic Edit (tool calls)' },
  { id: 'symbolic-echo', name: 'Symbolic Echo (text only)' },
  { id: 'symbolic-review', name: 'Symbolic Review (deterministic diff lint)' },
];

/** Authentication/trust context for per-request capability headers. */
export interface RequestConfigGate {
  /** True only when the request proved its API credential (or signed capability). */
  authenticated?: boolean;
  /** Server-side explicit trust for capability headers without a client credential. */
  allowCapabilities?: boolean;
  /** Server-side opt-in required before a request may choose testCommand. */
  allowTestCommand?: boolean;
}

/** Per-request overrides carried on headers, folded over the ambient config. */
export function mergeRequestConfig(
  base: Opts,
  headers: Record<string, unknown> = {},
  gate: RequestConfigGate = {},
): Opts {
  const out: Opts = { ...base };
  const normalized: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(headers || {})) normalized[key.toLowerCase()] = value;
  const h = normalized;
  const capabilitiesAllowed = gate.authenticated === true
    || gate.allowCapabilities === true
    || base.allowRequestCapabilities === true;
  const testCommandAllowed = capabilitiesAllowed
    && (gate.allowTestCommand === true || base.allowRequestTestCommand === true);
  // Preference headers only shape output; they are not privileged.
  const prefer = h['x-symbolic-prefer'];
  if (prefer !== undefined) {
    const value = String(prefer).trim().toLowerCase();
    if ((ENUMS.prefer as readonly string[]).includes(value)) out.prefer = value;
  }
  const preflight = h['x-symbolic-preflight'];
  if (preflight !== undefined) out.preflightRead = bool(preflight, out.preflightRead);
  const verify = h['x-symbolic-verify'];
  if (verify !== undefined) out.verify = bool(verify, out.verify);
  // Capability headers can execute commands, widen file scope or relocate root.
  const testAfter = h['x-symbolic-test'] ?? h['x-symbolic-test-after-edit'];
  if (testAfter !== undefined && capabilitiesAllowed) out.testAfterEdit = bool(testAfter, out.testAfterEdit);
  const testCommand = h['x-symbolic-test-command'];
  if (testCommand !== undefined && testCommandAllowed && String(testCommand).trim()) {
    out.testCommand = String(testCommand).trim();
  }
  const hasRootHeader = Object.prototype.hasOwnProperty.call(h, 'x-symbolic-root');
  const root = hasRootHeader ? h['x-symbolic-root'] : undefined;
  let requestRoot: string | null = null;
  if (capabilitiesAllowed && root) {
    const requested = String(root);
    if (!base.root) {
      out.root = requested;
      requestRoot = requested;
    } else {
      const baseRoot = resolve(String(base.root));
      const abs = resolve(baseRoot, requested);
      const rel = relative(baseRoot, abs);
      // A request may pick a root inside the configured one, never widen it.
      if (!rel.startsWith('..') && !isAbsolute(rel)) {
        out.root = abs;
        requestRoot = abs;
      }
    }
  }
  if (hasRootHeader) {
    // An explicit header (including an empty value) scopes the request: null
    // means "no per-request root", so resolution must not silently substitute a
    // server default. An absent header leaves requestRoot undefined so the
    // server can use the conversation environment or its default project root.
    out.requestRoot = requestRoot;
  } else {
    delete out.requestRoot;
  }
  const lang = h['x-symbolic-lang'];
  if (lang !== undefined) {
    const value = String(lang).trim();
    if (/^(?:auto|off|[A-Za-z0-9_+-]+)$/.test(value)) out.lang = value;
  }
  if (capabilitiesAllowed && Object.prototype.hasOwnProperty.call(h, 'x-symbolic-allow-generated')) {
    out.allowGenerated = bool(h['x-symbolic-allow-generated'], out.allowGenerated);
  }
  if (capabilitiesAllowed && Object.prototype.hasOwnProperty.call(h, 'x-symbolic-allow-paths')) {
    out.allowPaths = String(h['x-symbolic-allow-paths'] ?? '').split(',').map((s) => s.trim()).filter(Boolean);
  }
  const variant = h['x-symbolic-variant'];
  if (variant !== undefined) {
    const value = String(variant).trim().toLowerCase();
    if (/^[a-z0-9_-]+$/.test(value)) out.variant = value;
  }
  const numericHeader = (headerKey: string, configKey: 'contextWindow' | 'advertisedContext'): number | null => {
    const raw = h[headerKey];
    if (raw === undefined) return null;
    const field = NUMERIC_CONFIG_SCHEMA.find((f) => f.key === configKey);
    if (!field) return null;
    const parsed = Number(raw);
    if (!Number.isFinite(parsed) || parsed < field.min || parsed > field.max || !Number.isInteger(parsed)) return null;
    return parsed;
  };
  const contextWindow = numericHeader('x-symbolic-context-window', 'contextWindow');
  if (contextWindow !== null) {
    out.contextWindow = contextWindow;
    out.contextWindowExplicit = true;
  }
  const advertised = numericHeader('x-symbolic-advertised-context', 'advertisedContext');
  if (advertised !== null) out.advertisedContext = advertised;
  return out;
}
