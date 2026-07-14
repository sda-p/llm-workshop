import { useEffect, useState } from "react";
import type { ContentPart, Message } from "../lib/api";

const ROLES = ["system", "user", "assistant", "tool"];
const PART_TYPES = ["text", "image", "audio", "video"];

type Mode = "text" | "parts" | "json";

/** The backend takes a data: URL and hands the bytes to the model. */
function readAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

function attachmentSize(dataUrl: string): string {
  // base64 is 4 bytes per 3, near enough for a label.
  const bytes = (dataUrl.length - dataUrl.indexOf(",") - 1) * 0.75;
  return bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.round(bytes / 1e3)} kB`;
}

function modeOf(message: Message): Mode {
  return Array.isArray(message.content) ? "parts" : "text";
}

interface Props {
  message: Message;
  index: number;
  count: number;
  onChange: (message: Message) => void;
  onRemove: () => void;
  onMove: (delta: number) => void;
}

export function MessageEditor({ message, index, count, onChange, onRemove, onMove }: Props) {
  const [mode, setMode] = useState<Mode>(modeOf(message));
  // JSON mode keeps its own draft: a half-typed object is invalid JSON, and
  // wiping the conversation on every keystroke would be unusable.
  const [draft, setDraft] = useState("");
  const [jsonError, setJsonError] = useState<string | null>(null);

  useEffect(() => {
    if (mode === "json") {
      setDraft(JSON.stringify(message, null, 2));
      setJsonError(null);
    }
    // Only when entering JSON mode -- re-syncing on every message change would
    // fight the user's cursor.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode]);

  function switchMode(next: Mode) {
    if (next === mode) return;
    if (next === "parts" && !Array.isArray(message.content)) {
      const text = typeof message.content === "string" ? message.content : "";
      onChange({ ...message, content: text ? [{ type: "text", text }] : [] });
    } else if (next === "text" && Array.isArray(message.content)) {
      const text = message.content
        .filter((p) => p.type === "text" && typeof p.text === "string")
        .map((p) => p.text)
        .join("\n");
      onChange({ ...message, content: text });
    }
    setMode(next);
  }

  function applyJson(value: string) {
    setDraft(value);
    try {
      const parsed = JSON.parse(value);
      if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
        setJsonError("A message must be a JSON object");
        return;
      }
      if (typeof parsed.role !== "string") {
        setJsonError("A message needs a string 'role'");
        return;
      }
      setJsonError(null);
      onChange(parsed as Message);
    } catch (error) {
      setJsonError((error as Error).message);
    }
  }

  const parts: ContentPart[] = Array.isArray(message.content) ? message.content : [];

  function updatePart(i: number, patch: Partial<ContentPart>) {
    const next = parts.map((p, j) => (j === i ? { ...p, ...patch } : p));
    onChange({ ...message, content: next });
  }

  return (
    <div className="message">
      <div className="message-header">
        <select
          value={message.role}
          onChange={(e) => onChange({ ...message, role: e.target.value })}
        >
          {ROLES.map((role) => (
            <option key={role}>{role}</option>
          ))}
          {!ROLES.includes(message.role) && <option>{message.role}</option>}
        </select>

        <div className="mode-switch">
          {(["text", "parts", "json"] as Mode[]).map((m) => (
            <button key={m} className={mode === m ? "on" : ""} onClick={() => switchMode(m)}>
              {m}
            </button>
          ))}
        </div>

        <div className="spacer" />
        <button className="ghost tiny" onClick={() => onMove(-1)} disabled={index === 0} title="Move up">
          ↑
        </button>
        <button
          className="ghost tiny"
          onClick={() => onMove(1)}
          disabled={index === count - 1}
          title="Move down"
        >
          ↓
        </button>
        <button className="ghost tiny" onClick={onRemove} title="Remove">
          ✕
        </button>
      </div>

      <div className="message-body">
        {mode === "text" && (
          <textarea
            rows={3}
            placeholder="Message content…"
            value={typeof message.content === "string" ? message.content : ""}
            onChange={(e) => onChange({ ...message, content: e.target.value })}
          />
        )}

        {mode === "parts" && (
          <>
            {parts.map((part, i) => (
              <div className="part" key={i}>
                <select
                  value={part.type}
                  onChange={(e) => updatePart(i, { type: e.target.value })}
                >
                  {PART_TYPES.map((t) => (
                    <option key={t}>{t}</option>
                  ))}
                  {!PART_TYPES.includes(part.type) && <option>{part.type}</option>}
                </select>

                {part.type === "text" ? (
                  <textarea
                    rows={2}
                    placeholder="Text…"
                    value={part.text ?? ""}
                    onChange={(e) => updatePart(i, { text: e.target.value })}
                  />
                ) : (
                  <div style={{ flex: 1, display: "flex", gap: 6, alignItems: "center" }}>
                    {part.url ? (
                      <>
                        {part.type === "image" && (
                          <img
                            src={part.url}
                            alt=""
                            style={{
                              height: 44,
                              width: 44,
                              objectFit: "cover",
                              borderRadius: 4,
                              border: "1px solid var(--border-bright)",
                            }}
                          />
                        )}
                        {part.type === "audio" && (
                          // Hear what you are about to feed the model. It is
                          // downmixed and resampled on the way in, but this is the
                          // file you picked.
                          <audio src={part.url} controls style={{ height: 32, maxWidth: 240 }} />
                        )}
                        {part.type === "video" && (
                          <video
                            src={part.url}
                            controls
                            muted
                            style={{ height: 72, maxWidth: 160, borderRadius: 4 }}
                          />
                        )}
                        <span className="faint mono" style={{ fontSize: 11 }}>
                          {attachmentSize(part.url)} attached
                        </span>
                        <button className="ghost tiny" onClick={() => updatePart(i, { url: "" })}>
                          clear
                        </button>
                      </>
                    ) : (
                      <label
                        className="tiny"
                        style={{
                          border: "1px solid var(--border-bright)",
                          borderRadius: 5,
                          padding: "4px 9px",
                          cursor: "pointer",
                          background: "var(--bg-raised)",
                          color: "var(--text)",
                        }}
                      >
                        Choose {part.type}…
                        <input
                          type="file"
                          accept={`${part.type}/*`}
                          style={{ display: "none" }}
                          onChange={async (e) => {
                            const file = e.target.files?.[0];
                            if (file) updatePart(i, { url: await readAsDataUrl(file) });
                          }}
                        />
                      </label>
                    )}
                  </div>
                )}

                <button
                  className="ghost tiny"
                  onClick={() =>
                    onChange({ ...message, content: parts.filter((_, j) => j !== i) })
                  }
                >
                  ✕
                </button>
              </div>
            ))}
            <div className="row">
              <button
                className="tiny"
                onClick={() => onChange({ ...message, content: [...parts, { type: "text", text: "" }] })}
              >
                + text
              </button>
              <button
                className="tiny"
                onClick={() => onChange({ ...message, content: [...parts, { type: "image" }] })}
              >
                + image
              </button>
              <button
                className="tiny"
                onClick={() => onChange({ ...message, content: [...parts, { type: "audio" }] })}
              >
                + audio
              </button>
              <button
                className="tiny"
                onClick={() => onChange({ ...message, content: [...parts, { type: "video" }] })}
              >
                + video
              </button>
              <span className="faint" style={{ fontSize: 11 }}>
                Parts reach the template as-is
              </span>
            </div>
          </>
        )}

        {mode === "json" && (
          <>
            <textarea
              rows={8}
              value={draft}
              onChange={(e) => applyJson(e.target.value)}
              spellCheck={false}
            />
            {jsonError ? (
              <div className="error" style={{ fontSize: 12, marginTop: 4 }}>
                {jsonError}
              </div>
            ) : (
              <div className="faint" style={{ fontSize: 11, marginTop: 4 }}>
                Every key here reaches the template — tool_calls, reasoning_content, anything.
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
