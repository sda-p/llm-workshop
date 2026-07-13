import { useMemo, useState } from "react";
import { formatBytes, formatParams, type ModelDetail } from "../lib/api";

/** GGUF arrays we skipped come back as a summary rather than 131k strings. */
interface ArraySummary {
  __array__: true;
  element_type: string;
  length: number;
  preview: unknown[];
}

function isSummary(value: unknown): value is ArraySummary {
  return typeof value === "object" && value !== null && "__array__" in value;
}

function display(value: unknown): string {
  if (isSummary(value)) {
    const preview = value.preview.map((v) => JSON.stringify(v)).join(", ");
    return `${value.element_type}[${value.length.toLocaleString()}] — ${preview}, …`;
  }
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}

export function MetadataView({ model }: { model: ModelDetail }) {
  const [query, setQuery] = useState("");

  const entries = useMemo(() => {
    const all = Object.entries(model.raw_metadata);
    const needle = query.trim().toLowerCase();
    const matched = needle
      ? all.filter(
          ([key, value]) =>
            key.toLowerCase().includes(needle) ||
            display(value).toLowerCase().includes(needle),
        )
      : all;
    return matched.sort(([a], [b]) => a.localeCompare(b));
  }, [model.raw_metadata, query]);

  return (
    <>
      <div className="stat-row">
        <div className="stat">
          <span className="stat-value">{formatParams(model.parameters) ?? "—"}</span>
          <span className="stat-label">params</span>
        </div>
        <div className="stat">
          <span className="stat-value">{formatBytes(model.size_bytes)}</span>
          <span className="stat-label">
            on disk{model.shards > 1 ? ` · ${model.shards} files` : ""}
          </span>
        </div>
        <div className="stat">
          <span className="stat-value">{model.context_length?.toLocaleString() ?? "—"}</span>
          <span className="stat-label">context</span>
        </div>
        <div className="stat">
          <span className="stat-value mono" style={{ fontSize: 13, paddingTop: 3 }}>
            {model.architecture ?? "—"}
          </span>
          <span className="stat-label">architecture</span>
        </div>
      </div>

      {model.projector && (
        <div className="banner" style={{ borderColor: "var(--border-bright)" }}>
          <span>👁</span>
          <div>
            <strong>Projector attached</strong> — this model can see.
            <div className="mono dim" style={{ fontSize: 12, marginTop: 2 }}>
              {model.projector.filename} · {model.projector.projector_type ?? "unknown type"} ·{" "}
              {model.projector.modalities.join("+")} · {formatBytes(model.projector.size_bytes)}
            </div>
          </div>
        </div>
      )}

      {model.error && (
        <div className="banner bad">
          <span>✕</span>
          <div>{model.error}</div>
        </div>
      )}

      <div style={{ marginBottom: 10 }}>
        <input
          placeholder={`Filter ${Object.keys(model.raw_metadata).length} keys…`}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </div>

      <dl className="kv">
        {entries.map(([key, value]) => (
          <div key={key} style={{ display: "contents" }}>
            <dt>{key}</dt>
            <dd className={isSummary(value) ? "dim" : undefined}>{display(value)}</dd>
          </div>
        ))}
      </dl>

      <div className="faint mono" style={{ fontSize: 11, marginTop: 14, wordBreak: "break-all" }}>
        {model.path}
      </div>
    </>
  );
}
