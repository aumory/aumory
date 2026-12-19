# @aumory/sdk

Run the Aumory coding agent from Node.js. Requires the `aumory` CLI on `PATH` (signed in).

```ts
import { run, stream } from "@aumory/sdk";

const { finalResponse } = await run("Summarize the README", { cwd: "./my-repo" });

for await (const event of stream("Fix the failing test", { permission: "auto_edit" })) {
  if (event.type === "tool_started") console.log("tool:", event.name);
}
```

Events are the same JSON objects `aumory exec --json` prints, one per line.
For a long-lived session (send several prompts, answer approvals), start
`aumory exec --mode rpc` and write `{"type":"send_prompt","session_id":"s","text":"..."}`
lines to its stdin.
