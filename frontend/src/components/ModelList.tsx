import { useMemo, useState } from "react";
import { formatBytes, formatParams, type ModelSummary } from "../lib/api";

interface Props {
  models: ModelSummary[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  onRefresh: () => void;
  refreshing: boolean;
  roots: string[];
}

export function ModelList({ models, selectedId, onSelect, onRefresh, refreshing, roots }: Props) {
  const [query, setQuery] = useState("");

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return models;
    return models.filter(
      (m) =>
        m.name.toLowerCase().includes(needle) ||
        (m.architecture ?? "").toLowerCase().includes(needle) ||
        m.path.toLowerCase().includes(needle),
    );
  }, [models, query]);

  return (
    <div className="pane">
      <div className="pane-header">
        <div className="brand">
          llm<span>·</span>workshop
        </div>
        <div className="spacer" />
        <button className="ghost tiny" onClick={onRefresh} disabled={refreshing} title="Re-scan for models">
          {refreshing ? <span className="spin">◠</span> : "↻"}
        </button>
      </div>

      <div style={{ padding: "8px 10px", borderBottom: "1px solid var(--border)" }}>
        <input
          placeholder={`Search ${models.length} model${models.length === 1 ? "" : "s"}…`}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </div>

      <div className="pane-body flush">
        {filtered.length === 0 && (
          <div className="empty">
            <div>No models found.</div>
            {roots.length > 0 && (
              <div className="faint mono" style={{ fontSize: 11 }}>
                Looked in: {roots.join(", ")}
              </div>
            )}
            <div className="faint" style={{ fontSize: 12 }}>
              Point <code>LLM_WORKSHOP_MODELS_DIR</code> at your model library.
            </div>
          </div>
        )}

        {filtered.map((model) => (
          <button
            key={model.id}
            className={`model ${model.id === selectedId ? "selected" : ""}`}
            onClick={() => onSelect(model.id)}
            title={model.path}
          >
            <div className="model-name">{model.name}</div>
            <div className="model-meta">
              <span className={`badge ${model.format === "gguf" ? "llama" : "hf"}`}>
                {model.backend}
              </span>
              {model.quantization && <span className="badge">{model.quantization}</span>}
              {formatParams(model.parameters) && (
                <span className="badge">{formatParams(model.parameters)}</span>
              )}
              <span className="badge">{formatBytes(model.size_bytes)}</span>
              {model.multimodal && (
                <span className="badge mm">{model.modalities.join("+") || "multimodal"}</span>
              )}
              {!model.has_chat_template && !model.error && (
                <span className="badge warn">no template</span>
              )}
              {model.error && <span className="badge warn">unreadable</span>}
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}
