import { useState } from "react";
import type { Sampling } from "../lib/api";

interface Props {
  sampling: Sampling;
  onChange: (sampling: Sampling) => void;
}

const FIELDS: { key: keyof Sampling; label: string; step: number; min: number; max: number }[] = [
  { key: "temperature", label: "temp", step: 0.05, min: 0, max: 2 },
  { key: "top_p", label: "top_p", step: 0.01, min: 0, max: 1 },
  { key: "top_k", label: "top_k", step: 1, min: 0, max: 200 },
  { key: "repeat_penalty", label: "rep_pen", step: 0.01, min: 0, max: 2 },
  { key: "max_tokens", label: "max_tok", step: 32, min: 1, max: 32768 },
];

export function SamplingPanel({ sampling, onChange }: Props) {
  const [open, setOpen] = useState(false);

  return (
    <>
      <button className="ghost tiny" onClick={() => setOpen(!open)}>
        {open ? "▾" : "▸"} sampling
      </button>

      {open && (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(96px, 1fr))",
            gap: 8,
            width: "100%",
            marginTop: 6,
          }}
        >
          {FIELDS.map(({ key, label, step, min, max }) => (
            <label key={key} style={{ fontSize: 11 }}>
              {label}
              <input
                type="number"
                step={step}
                min={min}
                max={max}
                value={sampling[key] as number}
                onChange={(e) =>
                  onChange({ ...sampling, [key]: Number(e.target.value) || 0 })
                }
                style={{ padding: "3px 6px", fontSize: 12 }}
              />
            </label>
          ))}
          <label style={{ fontSize: 11 }}>
            seed
            <input
              type="number"
              placeholder="random"
              value={sampling.seed ?? ""}
              onChange={(e) =>
                onChange({
                  ...sampling,
                  seed: e.target.value === "" ? null : Number(e.target.value),
                })
              }
              style={{ padding: "3px 6px", fontSize: 12 }}
            />
          </label>
        </div>
      )}
    </>
  );
}
