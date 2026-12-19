import { v4 as uuid } from 'uuid';
import type { query as claudeQuery, Options as ClaudeOptions, SpawnOptions, SpawnedProcess } from '@anthropic-ai/claude-agent-sdk';
import type { AgentType } from '../types/agents.js';
import type { AgentEvent } from '../types/events.js';
import type {
  AgentProvider,
  AgentSession,
  AgentSessionConfig,
  AgentSessionHooks,
  AgentResult,
  AgentAttachment,
} from '../types/providers.js';
import { diagnoseError, formatDiagnostic } from './diagnostics.js';
import { importOptionalPeer } from './peer-deps.js';
import { getSafeExtension, isAttachmentSizeValid } from './validation.js';
import { createUsageTracker, sumTokens } from './usage.js';

export interface ClaudeProviderOptions {
  model?: string;
  /** Permission mode for Claude Code (default: 'acceptEdits') */
  permissionMode?: 'default' | 'acceptEdits' | 'bypassPermissions' | 'plan' | 'dontAsk';
  /** Custom spawn function (e.g., to run Claude Code as a non-root user) */
  spawnClaudeCodeProcess?: (options: SpawnOptions) => SpawnedProcess;
}

type ClaudePermissionMode = 'default' | 'acceptEdits' | 'bypassPermissions' | 'plan' | 'dontAsk' | 'auto';

type ClaudeImageMediaType = 'image/png' | 'image/jpeg' | 'image/gif' | 'image/webp';

type ContentBlock =
  | { type: 'text'; text: string }
  | { type: 'image'; source: { type: 'base64'; media_type: ClaudeImageMediaType; data: string } }
  | { type: 'document'; source: { type: 'base64'; media_type: 'application/pdf'; data: string }; title?: string };

function normalizeClaudeImageMediaType(mediaType: string): ClaudeImageMediaType | null {
  const normalized = mediaType.toLowerCase().trim().split(';')[0];
  switch (normalized) {
    case 'image/png':
    case 'image/jpeg':
    case 'image/gif':
    case 'image/webp':
      return normalized;
    case 'image/jpg':
      return 'image/jpeg';
    default:
      return null;
  }
}

/** Largest base64 PDF sent as a document block (a 10 MB file is about 13.4 MB in base64). */
const MAX_PDF_BASE64 = 15 * 1024 * 1024;

/** Build Claude SDK content blocks from a prompt and optional image attachments. Exported for testing. */
export function buildContentBlocks(prompt: string, attachments?: AgentAttachment[]): ContentBlock[] {
  const content: ContentBlock[] = [];
  if (attachments) {
    for (const att of attachments) {
      if (att.type === 'base64_image' && att.data && att.mediaType) {
        const mediaType = normalizeClaudeImageMediaType(att.mediaType);
        if (!mediaType || !getSafeExtension(mediaType)) {
          console.warn(`[claude-provider] rejected attachment with unsupported MIME type: ${att.mediaType}`);
          continue;
        }
        if (!isAttachmentSizeValid(att.data)) {
          console.warn(`[claude-provider] rejected oversized attachment (${(att.data.length / 1024 / 1024).toFixed(1)}MB)`);
          continue;
        }
        if (att.displayName) {
          content.push({ type: 'text', text: `[${att.displayName}]` });
        }
        content.push({
          type: 'image',
          source: { type: 'base64', media_type: mediaType, data: att.data },
        });
      } else if (att.type === 'base64_blob' && att.data && att.mediaType?.toLowerCase().split(';')[0].trim() === 'application/pdf') {
        // A PDF goes as a document content block (the API reads its text and pages).
        if (att.data.length > MAX_PDF_BASE64) {
          console.warn(`[claude-provider] rejected oversized PDF attachment (${(att.data.length / 1024 / 1024).toFixed(1)}MB)`);
          continue;
        }
        content.push({
          type: 'document',
          source: { type: 'base64', media_type: 'application/pdf', data: att.data },
          ...(att.displayName ? { title: att.displayName } : {}),
        });
      }
    }
  }
  content.push({ type: 'text', text: prompt });
  return content;
}

/**
 * Absolute paths a shell command names (`/x` or `~/x`), from a small shell scanner: a word counts
 * when, after quote removal, it starts with `/` or `~/` (also right after `=`: `VAR=/x`, `--out=/x`),
 * so redirection targets and quoted paths count, but a `/` inside quoted prose (a commit message,
 * an echo) does not. Heredoc bodies and comments are data and are skipped. Text that is code for
 * another shell or interpreter (`sh -c '...'`, `python -c "..."`, `node -e`, `eval`, an awk program,
 * a here-string, `$(...)` or backticks inside double quotes, an unterminated quote) is scanned loosely: any `/x` after a
 * blank, `=`, a quote, `(` , `,` or a redirection counts (over-flagging is the safe side).
 */
const LOOSE_PATH = /(?:^|[\s=<>'"(,])((?:~\/|\/)[^\s'"`;|&<>(),]*)/g;
const WORD_PATH = /^(?:[^=\s]*=)?((?:~\/|\/)[\s\S]*)$/;
const CODE_FLAG = /^(?:-[A-Za-z]*c|--command|eval|-e|--eval|-p|--print)$/;
const AWK = /^[gmn]?awk$/;
const DELIMITER = /^[A-Za-z_][\w-]*$/;

/** Exported for testing. */
export function shellPaths(command: string): string[] {
  const s = command;
  const out: string[] = [];
  const loose = (text: string): void => { for (const m of text.matchAll(LOOSE_PATH)) out.push(m[1]); };
  let i = 0;
  let word: string | null = null; // current word, quotes removed
  let wordLoose = false;
  let cmd: string | null = null; // command name of the current simple command
  let prev: string | null = null; // previous word of the current simple command
  let wantDelim = false; // after `<<`: the next word is a heredoc delimiter
  let hereString = false; // after `<<<`: the next word is shell input
  const heredocs: string[] = [];
  const codeArg = (): boolean => hereString || (prev !== null && CODE_FLAG.test(prev))
    || (cmd !== null && AWK.test(cmd.split('/').pop()!));
  const finish = (): void => {
    if (word === null) return;
    if (wantDelim) {
      // `$((1<<2))` is arithmetic, not a heredoc.
      if (DELIMITER.test(word)) heredocs.push(word);
      wantDelim = false;
    } else {
      const m = WORD_PATH.exec(word);
      if (m) out.push(m[1]);
      else if (wordLoose) loose(word);
      if (cmd === null) cmd = word;
    }
    prev = word;
    word = null;
    wordLoose = false;
    hereString = false;
  };
  const reset = (): void => { finish(); cmd = null; prev = null; };
  while (i < s.length) {
    const c = s[i];
    if (c === '\n') {
      reset();
      i++;
      // Heredoc bodies start on the next line; skip them up to each terminator.
      while (heredocs.length) {
        const end = s.indexOf('\n', i);
        const line = end === -1 ? s.slice(i) : s.slice(i, end);
        i = end === -1 ? s.length : end + 1;
        if (line.trim() === heredocs[0]) heredocs.shift();
        if (end === -1) break;
      }
      continue;
    }
    if (c === ' ' || c === '\t' || c === '\r') { finish(); i++; continue; }
    if (c === ';' || c === '|' || c === '&' || c === '(' || c === ')' || c === '`') { reset(); i++; continue; }
    if (c === '<' || c === '>') {
      finish();
      if (s.startsWith('<<<', i)) { i += 3; hereString = true; }
      else if (s.startsWith('<<', i)) { i += 2; if (s[i] === '-') i++; wantDelim = true; }
      else i++;
      continue;
    }
    if (c === '#' && word === null) {
      const end = s.indexOf('\n', i);
      i = end === -1 ? s.length : end;
      continue;
    }
    if (c === '\\') {
      if (s[i + 1] === '\n') { i += 2; continue; }
      word = (word ?? '') + (s[i + 1] ?? '');
      i += 2;
      continue;
    }
    if (c === "'" || c === '"') {
      const start = i;
      let text = '';
      let closed = false;
      i++;
      while (i < s.length) {
        const d = s[i];
        if (d === c) { closed = true; i++; break; }
        if (c === '"' && d === '\\' && i + 1 < s.length && '$`"\\\n'.includes(s[i + 1])) {
          if (s[i + 1] !== '\n') text += s[i + 1];
          i += 2;
          continue;
        }
        text += d;
        i++;
      }
      if (!closed) {
        loose(s.slice(start));
        word = null;
        return out;
      }
      if (codeArg() || (c === '"' && (text.includes('$(') || text.includes('`')))) wordLoose = true;
      word = (word ?? '') + text;
      continue;
    }
    word = (word ?? '') + c;
    i++;
  }
  finish();
  return out;
}

type PermissionHook = NonNullable<AgentSessionHooks['onPermissionRequest']>;
type ToolInput = Record<string, unknown>;
type CanUseTool = (
  toolName: string,
  input: ToolInput,
  options: { blockedPath?: string; [key: string]: unknown },
) => Promise<{ behavior: 'allow'; updatedInput: ToolInput } | { behavior: 'deny'; message: string }>;

/**
 * Routes the Claude Code permission prompts (Bash, edits outside the working directory, ...) to
 * `hooks.onPermissionRequest`, in the copilot request shape (`kind` shell/read/write with
 * `fullCommandText`/`possiblePaths`/`path`/`fileName`). Without the hook nothing changes (the
 * prompt is denied, as before). Absolute paths in a shell command become `possiblePaths`.
 * Exported for testing.
 */
export function claudeCanUseTool(hook: PermissionHook | undefined): CanUseTool | undefined {
  if (!hook) return undefined;
  return async (toolName, input, options) => {
    const request: { kind: string; [key: string]: unknown } = { kind: toolName, toolName };
    const filePath = typeof input?.file_path === 'string' ? input.file_path
      : typeof input?.notebook_path === 'string' ? input.notebook_path
        : typeof input?.path === 'string' ? input.path : undefined;
    if (toolName === 'Bash' || toolName === 'BashOutput') {
      const command = typeof input?.command === 'string' ? input.command : '';
      const paths = new Set(shellPaths(command));
      if (options?.blockedPath) paths.add(options.blockedPath);
      Object.assign(request, { kind: 'shell', fullCommandText: command, possiblePaths: [...paths] });
    } else if (['Write', 'Edit', 'MultiEdit', 'NotebookEdit'].includes(toolName)) {
      Object.assign(request, { kind: 'write', fileName: filePath ?? options?.blockedPath, path: filePath ?? options?.blockedPath });
    } else if (['Read', 'Glob', 'Grep', 'LS'].includes(toolName)) {
      Object.assign(request, { kind: 'read', path: filePath ?? options?.blockedPath });
    } else if (options?.blockedPath) {
      request.path = options.blockedPath;
    }
    try {
      const answer = await hook(request);
      if (answer?.kind === 'approved') return { behavior: 'allow', updatedInput: input };
    } catch { /* deny below */ }
    return { behavior: 'deny', message: 'Denied by the board (outside the working directory or refused by the person).' };
  };
}

/** Tool_use_id → tool name and Bash command, kept across messages. */
export type ClaudeToolUses = ReadonlyMap<string, { name: string; command?: string }>;

/** An event mapped from a Claude message, before the session adds id, contextId and timestamp. */
export type ClaudeMappedEvent = Pick<AgentEvent, 'type' | 'content' | 'metadata'>;

const TOOL_TEXT_LIMIT = 2000;
const TOOL_OUTPUT_LINES = 50;

function cutText(text: string): string {
  return text.length > TOOL_TEXT_LIMIT ? `${text.slice(0, TOOL_TEXT_LIMIT - 1)}…` : text;
}

function cutValues(value: unknown): unknown {
  if (typeof value === 'string') return cutText(value);
  if (Array.isArray(value)) return value.map(cutValues);
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, cutValues(v)]));
  }
  return value;
}

function toolResultText(content: unknown): string {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content
      .map(part => (part && part.type === 'text' && typeof part.text === 'string' ? part.text : ''))
      .filter(Boolean)
      .join('\n');
  }
  return '';
}

function firstString(input: Record<string, unknown>, keys: string[]): string | undefined {
  for (const key of keys) {
    const value = input?.[key];
    if (typeof value === 'string' && value) return value;
  }
  return undefined;
}

/**
 * Pure mapping of one Claude SDK message (`assistant` or `user`) to AgentEvents. `text` blocks
 * become `output`; `tool_use` blocks become `command`/`file_read`/`file_write`/`file_edit`/
 * `tool_call` with `<label>: <JSON input>` content (each string value of the input cut to 2000
 * characters); a Bash `tool_result` becomes `command_output` with the last 50 lines, and any
 * `tool_result` with `is_error` becomes `[tool error] <name>: <text>`. `toolUses` maps
 * tool_use_id → { name, command } across messages: it is never changed; the next state comes back
 * as `toolUses` (filled by `tool_use`, emptied by `tool_result`). `metadata.command`/`metadata.file`
 * come from the original input; only the values in the content JSON are cut. The events carry no
 * id, contextId nor timestamp (the session adds them). No tool event has empty content.
 */
export function mapClaudeMessage(
  message: unknown,
  toolUses: ClaudeToolUses,
): { events: ClaudeMappedEvent[]; toolUses: ClaudeToolUses } {
  const events: ClaudeMappedEvent[] = [];
  const next = new Map(toolUses);
  const push = (type: ClaudeMappedEvent['type'], content: string, metadata?: ClaudeMappedEvent['metadata']): void => {
    if (!content || !content.trim()) return;
    events.push({ type, content, ...(metadata ? { metadata } : {}) });
  };
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const msg = message as any;
  const content: unknown = msg?.message?.content;
  if (!Array.isArray(content)) return { events, toolUses: next };

  if (msg.type === 'assistant') {
    for (const block of content) {
      if (block?.type === 'text' && block.text) {
        events.push({ type: 'output', content: block.text }); // blank text is kept: only tool events drop blank content
      } else if (block?.type === 'tool_use' && typeof block.name === 'string') {
        const name: string = block.name;
        const input: Record<string, unknown> = block.input && typeof block.input === 'object' ? block.input : {};
        const json = JSON.stringify(cutValues(input)) ?? '{}';
        const command = name === 'Bash' && typeof input.command === 'string' ? input.command : undefined;
        if (typeof block.id === 'string') next.set(block.id, { name, command });
        if (name === 'Bash') {
          push('command', `bash: ${json}`, command !== undefined ? { command } : undefined);
        } else if (['Read', 'Glob', 'Grep', 'LS'].includes(name)) {
          const file = firstString(input, ['file_path', 'path', 'pattern']);
          push('file_read', `${name}: ${json}`, file ? { file } : undefined);
        } else if (name === 'Write') {
          const file = firstString(input, ['file_path']);
          push('file_write', `write: ${json}`, file ? { file } : undefined);
        } else if (['Edit', 'MultiEdit', 'NotebookEdit'].includes(name)) {
          const file = firstString(input, ['file_path', 'notebook_path']);
          push('file_edit', `${name}: ${json}`, file ? { file } : undefined);
        } else {
          push('tool_call', `${name}: ${json}`);
        }
      }
    }
  } else if (msg.type === 'user') {
    for (const block of content) {
      if (block?.type !== 'tool_result') continue;
      const use = typeof block.tool_use_id === 'string' ? next.get(block.tool_use_id) : undefined;
      if (use) next.delete(block.tool_use_id);
      const text = toolResultText(block.content);
      const metadata = use?.command !== undefined ? { command: use.command } : undefined;
      if (block.is_error === true) {
        push('command_output', `[tool error] ${use?.name ?? 'tool'}: ${cutText(text.trim() || 'error')}`, metadata);
      } else if (use?.name === 'Bash') {
        const lines = text.replace(/\s+$/, '').split('\n');
        const tail = lines.slice(-TOOL_OUTPUT_LINES).join('\n');
        push('command_output', tail.trim() ? tail : '[no output]', metadata);
      }
    }
  }
  return { events, toolUses: next };
}

export class ClaudeProvider implements AgentProvider {
  /** The pure Claude message → AgentEvent mapping (mapClaudeMessage), exposed for contract tests. */
  static mapMessage = mapClaudeMessage;

  readonly name: AgentType = 'claude';
  readonly displayName = 'Claude Code';
  readonly model: string;
  private permissionMode: 'default' | 'acceptEdits' | 'bypassPermissions' | 'plan' | 'dontAsk';
  private spawnFn?: (options: SpawnOptions) => SpawnedProcess;
  private modelOverride?: string;

  constructor(options?: ClaudeProviderOptions) {
    this.modelOverride = options?.model || process.env.CLAUDE_MODEL;
    this.model = this.modelOverride || 'configured default';
    this.permissionMode = options?.permissionMode || 'acceptEdits';
    this.spawnFn = options?.spawnClaudeCodeProcess;
  }

  async start(): Promise<void> {
    console.log(`[claude-provider] ready (model: ${this.model})`);
  }

  async stop(): Promise<void> {
    // Stateless — nothing to clean up
  }

  async createSession(config: AgentSessionConfig): Promise<AgentSession> {
    const model = config.model || this.modelOverride;
    const effort = config.effort;
    // An isolated session takes only the project's own settings (CLAUDE.md, rules, skills): no user
    // settings, plugins, auto-memory or claude.ai connectors, and no MCP server but the ones passed
    // here. `settingSources: ['project']` alone still reads the user's CLAUDE.md when the working
    // directory is under the home folder, so it is excluded by path. `tools` is the set of built-in
    // tools the model sees (not an approval list). Without ToolSearch in it the session's MCP tools
    // load directly; alwaysLoad keeps that explicit.
    const isolation = config.isolation;
    // Fast mode is a flag-tier settings overlay (`fastMode: true`), merged with the isolation
    // overlay. Without it the SDK reports fast_mode_state 'off' (sdk_opt_in_required).
    const fastSettings = config.fastMode ? { fastMode: true } : {};
    const isolationOptions: Partial<ClaudeOptions> = isolation ? {
      settingSources: ['project'],
      strictMcpConfig: true,
      settings: {
        autoMemoryEnabled: false,
        disableClaudeAiConnectors: true,
        ...(isolation.excludeInstructions?.length ? { claudeMdExcludes: isolation.excludeInstructions } : {}),
        ...fastSettings,
      },
      ...(isolation.tools ? { tools: isolation.tools } : {}),
    } : config.fastMode ? { settings: fastSettings } : {};
    const sessionMcpServers = config.mcpServers && Object.keys(config.mcpServers).length ? config.mcpServers : undefined;
    const mcpServers = sessionMcpServers && isolation
      ? Object.fromEntries(Object.entries(sessionMcpServers).map(([name, server]) => [name, { ...server, alwaysLoad: true }]))
      : sessionMcpServers;
    // Per-session permissions: 'bypass' skips every check (the SDK requires the explicit
    // allowDangerouslySkipPermissions flag); 'ask' uses 'default' so edits reach canUseTool too;
    // 'auto' is Claude Code's auto mode (a classifier decides; canUseTool only when it cannot).
    const bypass = config.permissions === 'bypass';
    const permissionMode: ClaudePermissionMode = bypass ? 'bypassPermissions'
      : config.permissions === 'ask' ? 'default'
        : config.permissions === 'auto' ? 'auto'
          : this.permissionMode;
    const spawnFn = this.spawnFn;
    const canUseTool = bypass ? undefined : claudeCanUseTool(config.hooks?.onPermissionRequest);
    let sessionId: string | null = config.resumeSessionId || null;
    let aborted = false;
    let sawResult = false; // the last query got a `result` message (send rejects without one)
    let toolUses: ClaudeToolUses = new Map(); // tool_use_id → { name, command } (state of mapClaudeMessage)
    let resultError: string | undefined; // the last query's `result` was `success` with is_error (send rejects with it)
    // Tokens are summed from each assistant message (deduplicated by message id: the SDK repeats
    // the message once per content block); the context is the latest main-loop message.
    // total_cost_usd is cumulative for one query() and may carry the earlier turns of a resumed
    // session, so a lower total means a fresh count (added), a higher one the same running count
    // (only the difference is added).
    const usage = createUsageTracker(config.onUsage);
    let costTotal = 0;
    let lastQueryCost = 0;

    // Mutex — Claude SDK doesn't support concurrent queries
    let queryLock: Promise<void> = Promise.resolve();
    function withLock<T>(fn: () => Promise<T>): Promise<T> {
      const prev = queryLock;
      let resolve: () => void;
      queryLock = new Promise<void>(r => { resolve = r; });
      return prev.then(fn).finally(() => resolve!());
    }

    async function runQuery(
      prompt: string,
      attachments: AgentAttachment[] | undefined,
      onEvent: AgentSessionConfig['onEvent'],
      contextId: string,
    ): Promise<AgentResult> {
      let result: AgentResult = { status: 'complete' };
      sawResult = false;
      resultError = undefined;
      const { query } = await importOptionalPeer<typeof import('@anthropic-ai/claude-agent-sdk')>('Claude Code', '@anthropic-ai/claude-agent-sdk');
      const contentBlocks = buildContentBlocks(prompt, attachments);
      const messageGenerator = createMessageGenerator(contentBlocks) as Parameters<typeof claudeQuery>[0]['prompt'];

      const response = query({
        prompt: messageGenerator,
        options: {
          ...(model ? { model } : {}),
          ...(effort ? { effort } : {}),
          ...isolationOptions,
          ...(mcpServers ? { mcpServers, allowedTools: Object.keys(mcpServers).map(name => `mcp__${name}`) } : {}),
          cwd: config.workingDirectory,
          permissionMode,
          ...(bypass ? { allowDangerouslySkipPermissions: true } : {}),
          systemPrompt: config.systemPrompt,
          ...(sessionId ? { resume: sessionId } : {}),
          ...(spawnFn ? { spawnClaudeCodeProcess: spawnFn } : {}),
          ...(canUseTool ? { canUseTool: canUseTool as unknown as ClaudeOptions['canUseTool'] } : {}),
        },
      });

      for await (const message of response) {
        if (aborted) break;

        switch (message.type) {
          case 'system':
            if ('subtype' in message && message.subtype === 'init') {
              sessionId = message.session_id;
            }
            break;

          case 'assistant':
          case 'user': {
            if (message.type === 'assistant' && usage && message.message?.usage) {
              const u = message.message.usage;
              usage.call(message.message.id, {
                inputTokens: u.input_tokens, outputTokens: u.output_tokens,
                cacheReadTokens: u.cache_read_input_tokens, cacheWriteTokens: u.cache_creation_input_tokens,
              });
              if (!message.parent_tool_use_id) {
                usage.model(message.message.model);
                usage.context(sumTokens(u.input_tokens, u.cache_read_input_tokens, u.cache_creation_input_tokens, u.output_tokens));
              }
              usage.emit();
            }
            const mapped = mapClaudeMessage(message, toolUses);
            toolUses = mapped.toolUses;
            for (const event of mapped.events) onEvent({ id: uuid(), contextId, timestamp: Date.now(), ...event });
            break;
          }

          case 'stream_event':
            if (message.event?.type === 'content_block_delta') {
              const delta = message.event.delta;
              if (delta && 'text' in delta) {
                onEvent({
                  id: uuid(), contextId, type: 'output',
                  content: delta.text, timestamp: Date.now(),
                });
              }
            }
            break;

          case 'tool_progress':
            // No event; the tool_use/tool_result events show the call.
            break;

          case 'result':
            sawResult = true;
            if (usage) {
              const total = message.total_cost_usd;
              // Crash/startup-error results may carry a zeroed total: skip it, keep the reference.
              if (typeof total === 'number' && total > 0) {
                costTotal += total >= lastQueryCost ? total - lastQueryCost : total;
                lastQueryCost = total;
                usage.cost(costTotal);
              }
              const windows = Object.values(message.modelUsage ?? {})
                .map(m => m?.contextWindow)
                .filter((w): w is number => typeof w === 'number' && w > 0);
              if (windows.length) usage.context(undefined, Math.max(...windows));
              usage.emit();
            }
            if ('subtype' in message && message.subtype === 'success') {
              if (message.is_error === true) {
                resultError = typeof message.result === 'string' && message.result.trim() ? message.result : 'claude query failed';
              }
              onEvent({
                id: uuid(), contextId, type: 'complete',
                content: 'Claude Code completed the task.',
                timestamp: Date.now(),
              });
              result = { status: 'complete' };
            } else {
              const errors = 'errors' in message && Array.isArray(message.errors)
                ? message.errors.join('; ')
                : `Agent ended with status: ${'subtype' in message ? message.subtype : 'unknown'}`;
              onEvent({
                id: uuid(), contextId, type: 'error',
                content: errors, timestamp: Date.now(),
              });
              result = { status: 'failed', error: errors };
            }
            break;
        }
      }
      if (aborted) {
        return { status: 'failed', error: 'Execution aborted' };
      }
      return result;
    }

    const agentSession: AgentSession = {
      get sessionId() {
        return sessionId;
      },

      async execute(prompt: string, attachments?: AgentAttachment[]): Promise<AgentResult> {
        return withLock(async () => {
          try {
            const merged = [...(config.attachments || []), ...(attachments || [])];
            return await runQuery(prompt, merged.length ? merged : undefined, config.onEvent, config.contextId);
          } catch (err: unknown) {
            const message = err instanceof Error ? err.message : String(err);
            const diag = formatDiagnostic(diagnoseError('claude', message, config.workingDirectory));
            config.onEvent({
              id: uuid(), contextId: config.contextId, type: 'error',
              content: `Claude SDK error: ${diag}`, timestamp: Date.now(),
            });
            return { status: 'failed', error: diag };
          }
        });
      },

      async send(message: string, attachments?: AgentAttachment[]): Promise<void> {
        if (!sessionId) {
          throw new Error('Claude session not initialized — execute() must be called first');
        }
        // With `serializeTurns` (a slice) send rejects when the query fails or throws (the lock is
        // released either way); without it send resolves after the error event.
        await withLock(async () => {
          // A send queued behind a stopped/timed-out turn opens no query.
          if (config.serializeTurns && aborted) throw new Error('Execution aborted');
          let result: AgentResult | undefined;
          try {
            result = await runQuery(message, attachments, config.onEvent, config.contextId);
          } catch (err: unknown) {
            const msg = err instanceof Error ? err.message : String(err);
            const diag = formatDiagnostic(diagnoseError('claude', msg, config.workingDirectory));
            config.onEvent({
              id: uuid(), contextId: config.contextId, type: 'error',
              content: `Claude SDK error: ${diag}`, timestamp: Date.now(),
            });
            if (config.serializeTurns) throw err;
            return;
          }
          if (!config.serializeTurns) return;
          if (result?.status === 'failed') throw new Error(result.error || 'claude query failed');
          if (!sawResult) throw new Error('claude query failed');
          if (resultError !== undefined) throw new Error(resultError);
        });
      },

      async abort(): Promise<void> {
        aborted = true;
      },

      async destroy(): Promise<void> {
        // SDK handles cleanup automatically
      },
    };

    return agentSession;
  }
}

async function* createMessageGenerator(content: ContentBlock[]): AsyncGenerator<unknown> {
  yield {
    type: 'user' as const,
    message: {
      role: 'user' as const,
      content,
    },
    parent_tool_use_id: null,
    session_id: '',
  };
}
