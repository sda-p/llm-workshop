import { useState } from "react";
import type { TemplateMacroInfo, TemplateVariableInfo } from "../lib/api";

interface Props {
  variables: TemplateVariableInfo[];
  macros: TemplateMacroInfo[];
  extra: Record<string, unknown>;
  onExtra: (extra: Record<string, unknown>) => void;
  neutralize: string[];
  onNeutralize: (names: string[]) => void;
}

/** unset is a real, distinct state: a template that asks `is defined` can tell it
 *  apart from false, and Gemma-4's does. */
type Tri = "unset" | "true" | "false";

function triOf(value: unknown): Tri {
  if (value === undefined) return "unset";
  return value ? "true" : "false";
}

export function KnobsPanel({
  variables,
  macros,
  extra,
  onExtra,
  neutralize,
  onNeutralize,
}: Props) {
  const [open, setOpen] = useState(true);

  const neutralizable = macros.filter((m) => m.neutralizable);
  if (variables.length === 0 && neutralizable.length === 0) return null;

  const active = variables.filter((v) => extra[v.name] !== undefined).length + neutralize.length;

  function setVariable(name: string, value: unknown) {
    const next = { ...extra };
    if (value === undefined) delete next[name];
    else next[name] = value;
    onExtra(next);
  }

  return (
    <>
      <button className="ghost tiny" onClick={() => setOpen(!open)}>
        {open ? "▾" : "▸"} template{active > 0 && <span className="knob-count">{active}</span>}
      </button>

      {open && (
        <div className="knobs">
          {variables.map((variable) =>
            variable.kind === "boolean" ? (
              <div className="knob" key={variable.name}>
                <span className="mono knob-name" title={`${variable.name} (boolean)`}>
                  {variable.name}
                </span>
                <div className="mode-switch">
                  {(["unset", "false", "true"] as Tri[]).map((state) => (
                    <button
                      key={state}
                      className={triOf(extra[variable.name]) === state ? "on" : ""}
                      title={
                        state === "unset" && variable.checks_defined
                          ? "The template checks `is defined` — unset is not the same as false"
                          : undefined
                      }
                      onClick={() =>
                        setVariable(
                          variable.name,
                          state === "unset" ? undefined : state === "true",
                        )
                      }
                    >
                      {state}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="knob" key={variable.name}>
                <span className="mono knob-name">{variable.name}</span>
                <input
                  placeholder="unset — JSON value"
                  value={
                    extra[variable.name] === undefined
                      ? ""
                      : typeof extra[variable.name] === "string"
                        ? (extra[variable.name] as string)
                        : JSON.stringify(extra[variable.name])
                  }
                  onChange={(e) => {
                    const raw = e.target.value;
                    if (raw === "") return setVariable(variable.name, undefined);
                    // Accept JSON (numbers, true, lists) but fall back to the raw
                    // string, which is what most of these actually want.
                    try {
                      setVariable(variable.name, JSON.parse(raw));
                    } catch {
                      setVariable(variable.name, raw);
                    }
                  }}
                  style={{ padding: "2px 6px", fontSize: 12 }}
                />
              </div>
            ),
          )}

          {neutralizable.map((macro) => (
            <label className="knob" key={macro.name} style={{ cursor: "pointer" }}>
              <span className="mono knob-name" title={`${macro.name}(${macro.args.join(", ")})`}>
                {macro.name}()
              </span>
              <span className="row" style={{ gap: 5, fontSize: 11 }}>
                <input
                  type="checkbox"
                  style={{ width: "auto" }}
                  checked={neutralize.includes(macro.name)}
                  onChange={(e) =>
                    onNeutralize(
                      e.target.checked
                        ? [...neutralize, macro.name]
                        : neutralize.filter((n) => n !== macro.name),
                    )
                  }
                />
                neutralize
              </span>
            </label>
          ))}

          <div className="faint" style={{ fontSize: 11, gridColumn: "1 / -1" }}>
            Read from the template itself. Neutralizing a macro replaces it with a passthrough of
            its first argument — that's how you keep the scratchpads a template would otherwise
            strip from history.
          </div>
        </div>
      )}
    </>
  );
}
