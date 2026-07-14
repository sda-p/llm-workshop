import { useState } from "react";
import { ApiError, type ModelDetail, type RenderResponse } from "../lib/api";
import { copyToClipboard, download, slugify } from "../lib/export";
import { RawContext } from "./RawContext";
import { TokenTable } from "./TokenTable";
import { TemplateEditor } from "./TemplateEditor";
import { MetadataView } from "./MetadataView";

type Tab = "context" | "tokens" | "template" | "metadata";

interface Props {
  model: ModelDetail | null;
  render: RenderResponse | null;
  error: ApiError | null;
  pending: boolean;
  template: string | null;
  onTemplate: (template: string | null) => void;
  onNotify: (message: string) => void;
}

/** A 262k context makes any real prompt round to 0.0%, which reads as a bug. */
function percentOfContext(tokens: number, contextLength: number): string {
  const percent = (tokens / contextLength) * 100;
  if (percent > 0 && percent < 0.1) return "<0.1%";
  return `${percent.toFixed(1)}%`;
}

/** Tags whose token cost is wrong are worth stating in words, not just colour. */
function UnknownTagBanner({ render }: { render: RenderResponse }) {
  if (render.unknown_tags.length === 0) return null;

  const costs = new Map<string, number | null>();
  for (const tag of render.tags) {
    if (tag.kind === "unknown") costs.set(tag.text, tag.token_count);
  }

  return (
    <div className="banner warn">
      <span>⚠</span>
      <div>
        <strong>
          {render.unknown_tags.length} tag
          {render.unknown_tags.length === 1 ? "" : "s"} not in this model's vocabulary.
        </strong>{" "}
        The template emits them, but the model has no token for them — each is split into
        several ordinary tokens.
        <div className="mono" style={{ marginTop: 6, fontSize: 12 }}>
          {render.unknown_tags.map((tag) => {
            const cost = costs.get(tag);
            return (
              <div key={tag}>
                {tag}
                {cost != null && <span className="dim"> → {cost} tokens</span>}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

export function Inspector({
  model,
  render,
  error,
  pending,
  template,
  onTemplate,
  onNotify,
}: Props) {
  const [tab, setTab] = useState<Tab>("context");
  const [showTokens, setShowTokens] = useState(true);
  const [hoveredToken, setHoveredToken] = useState<number | null>(null);

  const tokenization = render?.tokenization ?? null;

  async function copyContext() {
    if (!render) return;
    const ok = await copyToClipboard(render.text);
    onNotify(ok ? "Raw context copied" : "Could not access the clipboard");
  }

  function saveContext() {
    if (!render || !model) return;
    download(`${slugify(model.name)}-context.txt`, render.text, "text/plain");
    onNotify("Exported raw context");
  }

  return (
    <div className="pane">
      <div className="tabs">
        {(["context", "tokens", "template", "metadata"] as Tab[]).map((t) => (
          <button key={t} className={`tab ${tab === t ? "on" : ""}`} onClick={() => setTab(t)}>
            {t === "context" ? "Raw context" : t[0].toUpperCase() + t.slice(1)}
          </button>
        ))}
        <div className="spacer" />
        {pending && (
          <span className="faint spin" style={{ alignSelf: "center", paddingRight: 10 }}>
            ◠
          </span>
        )}
      </div>

      <div className="pane-body">
        {!model && <div className="empty">Select a model to begin.</div>}

        {model && error && (
          <div className="banner bad">
            <span>✕</span>
            <div>
              <strong>
                {error.line != null ? `Template error on line ${error.line}` : "Render failed"}
              </strong>
              <div className="mono" style={{ marginTop: 4, fontSize: 12 }}>
                {error.message}
              </div>
            </div>
          </div>
        )}

        {model && tab === "context" && render && (
          <>
            <UnknownTagBanner render={render} />

            {render.media > 0 && (
              <div className="banner" style={{ borderColor: "var(--tag-media)" }}>
                <span>◈</span>
                <div>
                  <strong>
                    {render.media} attachment{render.media === 1 ? "" : "s"}.
                  </strong>{" "}
                  The backend replaces each placeholder with the encoder's embeddings on the way
                  in — 256 tokens for an image, 25 per second of audio — so the token count below{" "}
                  <em>understates</em> the real prompt.
                </div>
              </div>
            )}

            <div className="stat-row">
              <div className="stat">
                <span className="stat-value">{render.length.toLocaleString()}</span>
                <span className="stat-label">chars</span>
              </div>
              {tokenization && (
                <div className="stat">
                  <span className="stat-value">{tokenization.count.toLocaleString()}</span>
                  <span className="stat-label">tokens</span>
                </div>
              )}
              {model.context_length && tokenization && (
                <div className="stat">
                  <span className="stat-value">{percentOfContext(tokenization.count, model.context_length)}</span>
                  <span className="stat-label">of context</span>
                </div>
              )}
              <div className="stat">
                <span className="stat-value mono" style={{ fontSize: 13, paddingTop: 3 }}>
                  {render.template_source}
                </span>
                <span className="stat-label">template</span>
              </div>
              <div className="spacer" />
              <div className="row" style={{ alignSelf: "flex-end" }}>
                {tokenization?.aligned && (
                  <label className="row" style={{ gap: 4, cursor: "pointer", fontSize: 12 }}>
                    <input
                      type="checkbox"
                      style={{ width: "auto" }}
                      checked={showTokens}
                      onChange={(e) => setShowTokens(e.target.checked)}
                    />
                    token boundaries
                  </label>
                )}
                <button className="ghost tiny" onClick={copyContext}>
                  Copy
                </button>
                <button className="ghost tiny" onClick={saveContext}>
                  Save
                </button>
              </div>
            </div>

            <RawContext
              render={render}
              showTokens={showTokens && !!tokenization?.aligned}
              hoveredToken={hoveredToken}
              onHoverToken={setHoveredToken}
            />
          </>
        )}

        {model && tab === "tokens" && (
          <TokenTable
            tokenization={tokenization}
            hoveredToken={hoveredToken}
            onHoverToken={setHoveredToken}
            onNotify={onNotify}
          />
        )}

        {model && tab === "template" && (
          <TemplateEditor
            model={model}
            template={template}
            onTemplate={onTemplate}
            error={error}
          />
        )}

        {model && tab === "metadata" && <MetadataView model={model} />}
      </div>
    </div>
  );
}
