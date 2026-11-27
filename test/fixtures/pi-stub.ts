/**
 * A stand-in for the Pi `ExtensionAPI`, covering exactly what this extension
 * touches: tool and command registration, the events it listens to, and the
 * active/all tool sets it reads and writes.
 *
 * It lives in a fixture rather than in a test file so both extension tests
 * share one implementation of Pi's contract.
 */
import type { ExtensionAPI, ToolInfo } from "@earendil-works/pi-coding-agent";

export interface StubToolResult {
  content: Array<{ type: "text"; text: string }>;
  details?: Record<string, unknown>;
}

/** What the extension hands to `pi.registerTool`, as the stub sees it. */
export interface StubTool {
  name: string;
  label?: string;
  description?: string;
  promptSnippet?: string;
  parameters?: unknown;
  exposure?: ToolInfo["exposure"];
  defaultActive?: boolean;
  reachesTools?: (input: unknown) => unknown;
  execute: (toolCallId: string, params: Record<string, unknown>) => Promise<StubToolResult>;
}

export interface StubContext {
  ui: { notify(message: string, level?: string): void };
}

export interface StubCommand {
  description?: string;
  handler: (args: string, ctx: StubContext) => unknown;
}

export type StubEventHandler = (event: never, ctx: StubContext) => unknown;

export interface PiStub {
  /** Hand this to the extension under test. */
  api: ExtensionAPI;
  readonly tools: StubTool[];
  readonly commands: Map<string, StubCommand>;
  readonly events: Map<string, StubEventHandler[]>;
  /** Everything passed to `ctx.ui.notify`, in order. */
  readonly notifications: string[];
  /** Every array handed to `pi.setActiveTools`, in order. */
  readonly activeToolCalls: string[][];
  allTools: ToolInfo[];
  activeTools: string[];
  tool(name: string): StubTool;
  emit(event: string, payload?: unknown): Promise<void>;
  callTool(name: string, params?: Record<string, unknown>): Promise<StubToolResult>;
  runCommand(name: string, args?: string): Promise<string[]>;
}

/** A `ToolInfo` for the stub registry; only the fields the extension reads matter. */
export function toolInfo(name: string, overrides: Partial<ToolInfo> = {}): ToolInfo {
  return {
    name,
    description: `Stub tool ${name}`,
    exposure: "deferred",
    sourceInfo: {
      path: `stub:${name}`,
      source: "stub",
      scope: "temporary",
      origin: "top-level",
    },
    ...overrides,
  } as ToolInfo;
}

export function createPiStub(
  initial: { allTools?: ToolInfo[]; activeTools?: string[] } = {},
): PiStub {
  const tools: StubTool[] = [];
  const commands = new Map<string, StubCommand>();
  const events = new Map<string, StubEventHandler[]>();
  const notifications: string[] = [];
  const activeToolCalls: string[][] = [];
  let allTools = initial.allTools ?? [];
  let activeTools = initial.activeTools ?? [];

  const ctx: StubContext = {
    ui: {
      notify(message: string) {
        notifications.push(message);
      },
    },
  };

  const api = {
    registerTool(definition: StubTool) {
      tools.push(definition);
    },
    registerCommand(name: string, definition: StubCommand) {
      commands.set(name, definition);
    },
    on(event: string, handler: StubEventHandler) {
      events.set(event, [...(events.get(event) ?? []), handler]);
    },
    getAllTools() {
      return allTools;
    },
    getActiveTools() {
      return activeTools;
    },
    setActiveTools(names: string[]) {
      activeToolCalls.push(names);
      activeTools = names;
    },
  } as unknown as ExtensionAPI;

  return {
    api,
    tools,
    commands,
    events,
    notifications,
    activeToolCalls,
    get allTools() {
      return allTools;
    },
    set allTools(value: ToolInfo[]) {
      allTools = value;
    },
    get activeTools() {
      return activeTools;
    },
    set activeTools(value: string[]) {
      activeTools = value;
    },
    tool(name: string): StubTool {
      const found = tools.find((tool) => tool.name === name);
      if (!found) throw new Error(`no tool registered as ${name}`);
      return found;
    },
    async emit(event: string, payload?: unknown): Promise<void> {
      for (const handler of events.get(event) ?? []) {
        await handler(payload as never, ctx);
      }
    },
    async callTool(name: string, params: Record<string, unknown> = {}): Promise<StubToolResult> {
      const found = tools.find((tool) => tool.name === name);
      if (!found) throw new Error(`no tool registered as ${name}`);
      return found.execute(`call-${name}`, params);
    },
    async runCommand(name: string, args = ""): Promise<string[]> {
      const command = commands.get(name);
      if (!command) throw new Error(`no command registered as ${name}`);
      const seen = notifications.length;
      await command.handler(args, ctx);
      return notifications.slice(seen);
    },
  };
}
