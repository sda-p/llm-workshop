import type { ModelDetail, RuntimeStatus } from "../lib/api";

interface Props {
  model: ModelDetail | null;
  runtime: RuntimeStatus;
  busy: boolean;
  onLoad: () => void;
  onUnload: () => void;
  dtype: string;
  onDtype: (dtype: string) => void;
}

/** A checkpoint's declared dtype is not always one it survives: Gemma ships
 *  float16 and overflows to NaN in it. Worth being able to override before you
 *  spend a minute loading 24 GB. */
const DTYPES = ["auto", "bfloat16", "float16", "float32"];

const LABEL: Record<RuntimeStatus["state"], string> = {
  idle: "not loaded",
  loading: "loading…",
  ready: "ready",
  error: "failed",
};

/** Model residency. One model at a time — VRAM does not multiplex. */
export function RuntimeBar({
  model,
  runtime,
  busy,
  onLoad,
  onUnload,
  dtype,
  onDtype,
}: Props) {
  if (!model) return null;

  const isThisModel = runtime.model_id === model.id;
  const state = isThisModel ? runtime.state : "idle";
  const other = !isThisModel && runtime.state === "ready" ? runtime.model_name : null;

  const dot =
    state === "ready"
      ? "var(--tag-special)"
      : state === "loading"
        ? "var(--accent)"
        : state === "error"
          ? "var(--danger)"
          : "var(--text-faint)";

  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: 8,
        padding: "7px 12px",
        borderBottom: "1px solid var(--border)",
        background: "var(--bg-panel)",
        flexWrap: "wrap",
      }}
    >
      <span
        style={{
          width: 8,
          height: 8,
          borderRadius: "50%",
          background: dot,
          flexShrink: 0,
          animation: state === "loading" ? "pulse 1.2s ease-in-out infinite" : undefined,
        }}
      />
      <span style={{ fontSize: 12 }} className={state === "ready" ? undefined : "dim"}>
        {LABEL[state]}
      </span>

      {other && (
        <span className="faint" style={{ fontSize: 11 }}>
          ({other} is loaded — loading this one will evict it)
        </span>
      )}

      <div className="spacer" />

      {/* Only transformers takes a dtype; llama.cpp's is baked into the GGUF. */}
      {model.backend === "transformers" && state !== "ready" && (
        <select
          value={dtype}
          onChange={(e) => onDtype(e.target.value)}
          disabled={busy || state === "loading"}
          title="The checkpoint's declared dtype is not always one it survives"
          style={{ width: "auto", padding: "2px 6px", fontSize: 12 }}
        >
          {DTYPES.map((option) => (
            <option key={option} value={option}>
              {option}
            </option>
          ))}
        </select>
      )}

      {state === "ready" ? (
        <button className="ghost tiny" onClick={onUnload} disabled={busy || runtime.generating}>
          Unload
        </button>
      ) : (
        <button className="primary tiny" onClick={onLoad} disabled={busy || state === "loading"}>
          {state === "loading" ? "Loading…" : "Load model"}
        </button>
      )}

      {/* An error is fatal; a detail on a *ready* model is a warning worth reading
          (accelerate silently spilling layers to CPU, for one). */}
      {isThisModel && runtime.detail && (
        <div
          className={state === "error" ? "banner bad" : "banner warn"}
          style={{ margin: "6px 0 0", width: "100%", fontSize: 12 }}
        >
          <span>{state === "error" ? "✕" : "⚠"}</span>
          <div className="mono" style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>
            {runtime.detail}
          </div>
        </div>
      )}
    </div>
  );
}
