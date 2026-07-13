import type { Message, Sampling, TemplateMacroInfo, TemplateVariableInfo } from "../lib/api";
import { copyToClipboard, download, slugify, toChatML } from "../lib/export";
import { KnobsPanel } from "./KnobsPanel";
import { MessageEditor } from "./MessageEditor";
import { SamplingPanel } from "./SamplingPanel";

interface Props {
  messages: Message[];
  onChange: (messages: Message[]) => void;
  addGenerationPrompt: boolean;
  onAddGenerationPrompt: (value: boolean) => void;
  tokenize: boolean;
  onTokenize: (value: boolean) => void;
  modelName: string | null;
  onNotify: (message: string) => void;
  sampling: Sampling;
  onSampling: (sampling: Sampling) => void;
  onSend: () => void;
  onStop: () => void;
  canSend: boolean;
  generating: boolean;
  /** Speed of the last (or running) generation, shown once tokens arrive. */
  stats: string | null;
  variables: TemplateVariableInfo[];
  macros: TemplateMacroInfo[];
  extra: Record<string, unknown>;
  onExtra: (extra: Record<string, unknown>) => void;
  neutralize: string[];
  onNeutralize: (names: string[]) => void;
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
  sampling,
  onSampling,
  onSend,
  onStop,
  canSend,
  generating,
  stats,
  variables,
  macros,
  extra,
  onExtra,
  neutralize,
  onNeutralize,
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

  // Not a .pane itself: App owns the container so the runtime bar can sit inside
  // the same column.
  return (
    <>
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
          gap: 12,
          flexWrap: "wrap",
          alignItems: "center",
        }}
      >
        <label className="row" style={{ gap: 5, cursor: "pointer", fontSize: 12 }}>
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
          style={{ gap: 5, cursor: "pointer", fontSize: 12 }}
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

        <SamplingPanel sampling={sampling} onChange={onSampling} />

        <KnobsPanel
          variables={variables}
          macros={macros}
          extra={extra}
          onExtra={onExtra}
          neutralize={neutralize}
          onNeutralize={onNeutralize}
        />

        <div className="spacer" />

        {stats && (
          <span className="faint mono" style={{ fontSize: 11 }}>
            {stats}
          </span>
        )}

        {generating ? (
          <button onClick={onStop}>Stop</button>
        ) : (
          <button
            className="primary"
            onClick={onSend}
            disabled={!canSend}
            title={canSend ? "Generate a reply" : "Load the model first"}
          >
            Send ⏎
          </button>
        )}
      </div>
    </>
  );
}
