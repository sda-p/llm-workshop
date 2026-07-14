import type { Device, LoadOptions as Options, ModelDetail } from "../lib/api";
import { formatBytes } from "../lib/api";

interface Props {
  model: ModelDetail;
  devices: Device[];
  options: Options;
  onChange: (options: Options) => void;
  disabled: boolean;
}

const DTYPES = ["auto", "bfloat16", "float16", "float32"];

/**
 * Where a model goes, and in what precision.
 *
 * Both backends spread a model across every GPU they can see by default, and for
 * one that fits on a single card that is a pure loss — every forward pass then
 * pays PCIe for the privilege. `devices: null` means "decide for me" and picks one
 * card when one card will do; anything explicit is honoured exactly, including a
 * deliberately bad split you want to measure.
 */
export function LoadOptions({ model, devices, options, onChange, disabled }: Props) {
  const selected = options.devices; // null = auto

  function toggle(index: number) {
    // First click out of auto starts from just that GPU, which is the case people
    // actually want when they reach for this.
    if (selected === null) return onChange({ ...options, devices: [index] });

    const next = selected.includes(index)
      ? selected.filter((i) => i !== index)
      : [...selected, index].sort((a, b) => a - b);
    onChange({ ...options, devices: next });
  }

  return (
    <div className="load-options">
      <div className="load-row">
        <span className="load-label">devices</span>
        <div className="row" style={{ flexWrap: "wrap", gap: 5 }}>
          <button
            className={`chip ${selected === null ? "on" : ""}`}
            disabled={disabled}
            onClick={() => onChange({ ...options, devices: null })}
            title="Use one GPU when the model fits on one; spread only when it must"
          >
            auto
          </button>

          {devices.map((device) => (
            <button
              key={device.index}
              className={`chip ${selected?.includes(device.index) ? "on" : ""}`}
              disabled={disabled}
              onClick={() => toggle(device.index)}
              title={`${device.name} — ${formatBytes(device.free_bytes)} free of ${formatBytes(
                device.total_bytes,
              )}`}
            >
              cuda:{device.index}
              <span className="chip-sub">{formatBytes(device.free_bytes)} free</span>
            </button>
          ))}

          <button
            className={`chip ${selected?.length === 0 ? "on" : ""}`}
            disabled={disabled}
            onClick={() => onChange({ ...options, devices: [] })}
            title="No GPU at all — slow, but a real baseline"
          >
            cpu
          </button>
        </div>
      </div>

      {model.backend === "transformers" ? (
        <div className="load-row">
          <span className="load-label">dtype</span>
          <select
            value={options.dtype}
            disabled={disabled}
            onChange={(e) => onChange({ ...options, dtype: e.target.value })}
            style={{ width: "auto", padding: "2px 6px", fontSize: 12 }}
            title="A checkpoint's declared dtype is not always one it survives"
          >
            {DTYPES.map((dtype) => (
              <option key={dtype} value={dtype}>
                {dtype}
              </option>
            ))}
          </select>
          {options.dtype === "auto" && model.quantization === "float16" && (
            <span className="faint" style={{ fontSize: 11 }}>
              declares float16 — if generation returns NaN, try bfloat16
            </span>
          )}
        </div>
      ) : (
        <div className="load-row">
          <span className="load-label">context</span>
          <input
            type="number"
            min={256}
            step={1024}
            value={options.ctx_size}
            disabled={disabled}
            onChange={(e) =>
              onChange({ ...options, ctx_size: Number(e.target.value) || 4096 })
            }
            style={{ width: 90, padding: "2px 6px", fontSize: 12 }}
          />
          <span className="load-label">gpu layers</span>
          <input
            type="number"
            min={0}
            value={options.n_gpu_layers}
            disabled={disabled}
            onChange={(e) =>
              onChange({ ...options, n_gpu_layers: Number(e.target.value) || 0 })
            }
            style={{ width: 70, padding: "2px 6px", fontSize: 12 }}
            title="0 keeps every layer on the CPU"
          />
        </div>
      )}
    </div>
  );
}
