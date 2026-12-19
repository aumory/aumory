// Aumory'yi Node.js'ten çalıştırmak için küçük SDK.
// `aumory exec --json` sürecini başlatır ve her JSON satırını tipli bir olay
// olarak verir. Kurulu `aumory` ikilisini kullanır (PATH veya `binary`).
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";

/** Ajandan gelen olay; `type` alanı olay türünü belirtir. */
export interface AgentEvent {
  type: string;
  [key: string]: unknown;
}

export interface RunOptions {
  /** Çalışma klasörü (varsayılan: process.cwd()). */
  cwd?: string;
  model?: string;
  effort?: "off" | "low" | "medium" | "high" | "xhigh";
  /** Varsayılan read_only; dosya düzenlemek için "auto_edit" veya "full_auto". */
  permission?: "read_only" | "ask" | "auto_edit" | "full_auto";
  /** İsteme eklenecek görsel dosyaları. */
  images?: string[];
  /** Son cevabın uyması gereken JSON şeması dosyası. */
  outputSchema?: string;
  /** Saniye cinsinden süre sınırı. */
  timeout?: number;
  /** Son sohbete devam et. */
  resume?: boolean;
  binary?: string;
  signal?: AbortSignal;
}

export interface RunResult {
  /** Ajanın son cevabı. */
  finalResponse: string;
  events: AgentEvent[];
  exitCode: number;
}

function buildArgs(prompt: string, o: RunOptions): string[] {
  const args = ["exec", "--json"];
  if (o.cwd) args.push("--cd", o.cwd);
  if (o.model) args.push("--model", o.model);
  if (o.effort) args.push("--effort", o.effort);
  if (o.permission) args.push("--permission", o.permission);
  for (const image of o.images ?? []) args.push("--image", image);
  if (o.outputSchema) args.push("--output-schema", o.outputSchema);
  if (o.timeout) args.push("--timeout", String(o.timeout));
  if (o.resume) args.push("--resume");
  args.push(prompt);
  return args;
}

/** Olayları geldikçe verir; son olarak süreç bitince döner. */
export async function* stream(prompt: string, options: RunOptions = {}): AsyncGenerator<AgentEvent, number> {
  const child = spawn(options.binary ?? "aumory", buildArgs(prompt, options), {
    cwd: options.cwd,
    stdio: ["ignore", "pipe", "inherit"],
    signal: options.signal,
  });
  const exited = new Promise<number>((resolve) => child.on("close", (code) => resolve(code ?? 1)));
  for await (const line of createInterface({ input: child.stdout })) {
    if (!line.trim()) continue;
    try {
      yield JSON.parse(line) as AgentEvent;
    } catch {
      // JSON olmayan satırlar (ör. uyarılar) yok sayılır.
    }
  }
  return exited;
}

/** Görevi çalıştırır ve bitince son cevabı ile tüm olayları döner. */
export async function run(prompt: string, options: RunOptions = {}): Promise<RunResult> {
  const events: AgentEvent[] = [];
  let finalResponse = "";
  const it = stream(prompt, options);
  for (;;) {
    const next = await it.next();
    if (next.done) return { finalResponse, events, exitCode: next.value };
    const ev = next.value;
    events.push(ev);
    // Son cevap, son araç çağrısından sonra gelen metindir.
    if (ev.type === "turn_started" || ev.type === "tool_started") finalResponse = "";
    if (ev.type === "content_delta" && typeof ev.text === "string") finalResponse += ev.text;
  }
}
