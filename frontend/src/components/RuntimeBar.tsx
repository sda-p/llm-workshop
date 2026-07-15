import { useState } from "react";
import { formatBytes, type Adapter, type Device, type LoadOptions as Options, type ModelDetail, type RuntimeStatus } from "../lib/api";
import { LoadOptions } from "./LoadOptions";

interface Props {
  model: ModelDetail | null;
  runtime: RuntimeStatus;
  devices: Device[];
  adapters: Adapter[];
  busy: boolean;
  options: Options;
  onOptions: (options: Options) => void;
  onLoad: () => void;
  onUnload: () => void;
}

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
  devices,
  adapters,
  busy,
  options,
  onOptions,
  onLoad,
  onUnload,
}: Props) {
  const [open, setOpen] = useState(false);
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
    <div className="runtime-bar">
      <div className="row" style={{ width: "100%" }}>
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

        {/* Where the weights landed, and why. The interesting half is "why": a model
            put on one card is a model not paying PCIe on every forward pass. */}
        {state === "ready" && runtime.placement && (
          <span className="mono faint" style={{ fontSize: 11 }} title={runtime.placement_reason ?? ""}>
            {runtime.placement}
          </span>
        )}

        {/* The adapter riding on top of the base, when one is applied. */}
        {state === "ready" && runtime.lora && (
          <span
            className="mono"
            style={{ fontSize: 11, color: "var(--accent)" }}
            title="LoRA adapter applied on top of the base weights"
          >
            +lora:{runtime.lora}
          </span>
        )}

        {/* What is left after the weights — this is what the context has to live in,
            and the only honest way to tune a limit is to watch it move. */}
        {state === "ready" && Object.keys(runtime.free_after_load).length > 0 && (
          <span className="mono faint" style={{ fontSize: 11 }}>
            {Object.entries(runtime.free_after_load)
              .map(([index, free]) => `cuda:${index} ${formatBytes(free)} free`)
              .join(" · ")}
          </span>
        )}

        {other && (
          <span className="faint" style={{ fontSize: 11 }}>
            ({other} is loaded — loading this one will evict it)
          </span>
        )}

        <div className="spacer" />

        {state !== "ready" && (
          <button className="ghost tiny" onClick={() => setOpen(!open)}>
            {open ? "▾" : "▸"} options
          </button>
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
      </div>

      {open && state !== "ready" && (
        <LoadOptions
          model={model}
          devices={devices}
          adapters={adapters}
          options={options}
          onChange={onOptions}
          disabled={busy || state === "loading"}
        />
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
