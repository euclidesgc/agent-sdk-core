import type { AgentType } from './agents.js';
import type { AgentEvent } from './events.js';

export interface AgentResult {
  status: 'complete' | 'failed';
  error?: string;
}

export interface AgentAttachment {
  type: 'file' | 'base64_image' | 'base64_blob' | 'local_image';
  /** File path (for type 'file' or 'local_image') */
  path?: string;
  /** Display name for the attachment */
  displayName?: string;
  /** Base64-encoded data (for type 'base64_image' or 'base64_blob') */
  data?: string;
  /** MIME type (for type 'base64_image' or 'base64_blob') */
  mediaType?: string;
}

/** Per-session reasoning effort. Each provider maps it to its SDK's own option. */
export type AgentSessionEffort = 'low' | 'medium' | 'high';

/** Per-session permission handling (see AgentSessionConfig.permissions). */
export type AgentSessionPermissions = 'ask' | 'auto' | 'bypass';

/** Remote (Streamable HTTP) MCP server handed to one session. */
export interface AgentSessionMcpServer {
  type: 'http';
  url: string;
  headers?: Record<string, string>;
}

/**
 * Token usage of one session, as the provider's SDK reports it. Every token and cost field is the
 * running total for this AgentSession (all its execute/send calls), so the last report replaces
 * the earlier ones. A field the SDK does not report is left out (never 0).
 * Buckets do not overlap: inputTokens excludes cache reads and writes.
 */
export interface AgentUsageReport {
  model?: string;
  inputTokens?: number;
  outputTokens?: number;
  cacheReadTokens?: number;
  cacheWriteTokens?: number;
  /** Reasoning tokens, already counted in outputTokens. */
  reasoningTokens?: number;
  /** Estimated cost in USD (claude, opencode). */
  costUsd?: number;
  /** Tokens in the context window after the latest model call. */
  contextTokens?: number;
  /** Size of the model's context window. */
  contextWindow?: number;
}

export interface AgentSessionHooks {
  /** Intercept tool calls before execution (e.g., worktree path rewriting) */
  onPreToolUse?: (input: unknown) => unknown;
  /** Handle permission requests (e.g., deny-lists). May answer later (Promise): copilot and acp await it. */
  onPermissionRequest?: (request: { kind: string; [key: string]: unknown }) =>
    | { kind: 'approved' | 'denied-by-rules' }
    | Promise<{ kind: 'approved' | 'denied-by-rules' }>;
}

export interface AgentSessionConfig {
  contextId: string;
  workingDirectory: string;
  systemPrompt: string;
  onEvent: (event: AgentEvent) => void;
  /** Original repo path — used for worktree path rewriting */
  repoPath?: string;
  /** Resume a previous session by ID */
  resumeSessionId?: string;
  /** File/image attachments to include with messages */
  attachments?: AgentAttachment[];
  /** Optional hooks for middleware injection */
  hooks?: AgentSessionHooks;
  /** Model for this session only. Overrides the provider's constructor/env model. */
  model?: string;
  /** Reasoning effort for this session only. Omitted = provider/SDK default. */
  effort?: AgentSessionEffort;
  /** Remote MCP servers for this session only, keyed by server name. */
  mcpServers?: Record<string, AgentSessionMcpServer>;
  /** Set by the host for sessions that wait for their follow-ups (slices): `send` rejects when the turn fails; codex and copilot also run one turn at a time and an abort discards the queued ones. */
  serializeTurns?: boolean;
  /**
   * Permission handling for this session only. Omitted = the provider's default (hooks decide).
   * 'ask': the SDK raises every request it can (claude permissionMode 'default', so edits ask too).
   * 'auto': claude only, Claude Code's auto mode (a classifier approves or denies each call and
   * falls back to the onPermissionRequest hook when it cannot decide); other providers ignore it.
   * 'bypass': no prompts; each SDK's own bypass (claude bypassPermissions, codex approval never +
   * danger-full-access sandbox, copilot approves all, opencode answers every request 'once').
   */
  permissions?: AgentSessionPermissions;
  /** Called with the session's usage totals after each model call that reports usage. */
  onUsage?: (usage: AgentUsageReport) => void;
}

export interface AgentSession {
  execute(prompt: string, attachments?: AgentAttachment[]): Promise<AgentResult>;
  /** Send a follow-up message to a running agent session */
  send(message: string, attachments?: AgentAttachment[]): Promise<void>;
  abort(): Promise<void>;
  destroy(): Promise<void>;
  readonly sessionId: string | null;
}

export interface AgentProvider {
  readonly name: AgentType;
  readonly displayName: string;
  readonly model: string;

  start(): Promise<void>;
  stop(): Promise<void>;
  createSession(config: AgentSessionConfig): Promise<AgentSession>;
}
