import type { Message } from "../lib/api";
import { copyToClipboard, download, slugify, toChatML } from "../lib/export";
import { MessageEditor } from "./MessageEditor";

interface Props {
  messages: Message[];
  onChange: (messages: Message[]) => void;
  addGenerationPrompt: boolean;
  onAddGenerationPrompt: (value: boolean) => void;
  tokenize: boolean;
  onTokenize: (value: boolean) => void;
  modelName: string | null;
  onNotify: (message: string) => void;
}

export function Conversation({
  messages,
  onChange,
  addGenerationPrompt,
  onAddGenerationPrompt,
  tokenize,
  onTokenize,
  modelName,
  onNotify,
}: Props) {
  function update(index: number, message: Message) {
    onChange(messages.map((m, i) => (i === index ? message : m)));
  }

  function remove(index: number) {
    onChange(messages.filter((_, i) => i !== index));
  }

  function move(index: number, delta: number) {
    const target = index + delta;
    if (target < 0 || target >= messages.length) return;
    const next = [...messages];
    [next[index], next[target]] = [next[target], next[index]];
    onChange(next);
  }

  function add() {
    // Alternate user/assistant, which is what a conversation almost always wants.
    const last = messages[messages.length - 1];
    const role = last?.role === "user" ? "assistant" : "user";
    onChange([...messages, { role, content: "" }]);
  }

  async function copy() {
    const ok = await copyToClipboard(toChatML(messages));
    onNotify(ok ? "ChatML copied to clipboard" : "Could not access the clipboard");
  }

  function save() {
    download(`${slugify(modelName ?? "chat")}-chat.json`, toChatML(messages));
    onNotify("Exported ChatML");
  }

  return (
    <div className="pane">
      <div className="pane-header">
        <span className="pane-title">Conversation</span>
        <div className="spacer" />
        <button className="ghost tiny" onClick={copy} disabled={messages.length === 0}>
          Copy ChatML
        </button>
        <button className="ghost tiny" onClick={save} disabled={messages.length === 0}>
          Export
        </button>
      </div>

      <div className="pane-body">
        {messages.map((message, index) => (
          <MessageEditor
            key={index}
            message={message}
            index={index}
            count={messages.length}
            onChange={(m) => update(index, m)}
            onRemove={() => remove(index)}
            onMove={(delta) => move(index, delta)}
          />
        ))}

        <button onClick={add} style={{ width: "100%" }}>
          + Add message
        </button>
      </div>

      <div
        style={{
          padding: "8px 12px",
          borderTop: "1px solid var(--border)",
          display: "flex",
          gap: 14,
          flexWrap: "wrap",
        }}
      >
        <label className="row" style={{ gap: 5, cursor: "pointer" }}>
          <input
            type="checkbox"
            style={{ width: "auto" }}
            checked={addGenerationPrompt}
            onChange={(e) => onAddGenerationPrompt(e.target.checked)}
          />
          add_generation_prompt
        </label>

        <label
          className="row"
          style={{ gap: 5, cursor: "pointer" }}
          title="Tokenising a GGUF spawns llama-tokenize and takes about a second"
        >
          <input
            type="checkbox"
            style={{ width: "auto" }}
            checked={tokenize}
            onChange={(e) => onTokenize(e.target.checked)}
          />
          tokenize
        </label>
      </div>
    </div>
  );
}
