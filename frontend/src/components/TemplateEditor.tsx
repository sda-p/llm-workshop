import { useEffect, useState } from "react";
import type { ApiError, ModelDetail } from "../lib/api";

interface Props {
  model: ModelDetail;
  /** null means "use the model's own template". */
  template: string | null;
  onTemplate: (template: string | null) => void;
  error: ApiError | null;
}

/**
 * Edit the chat template and watch the rendered context change under it.
 *
 * The override is never written back to the model — this is a workbench, not an
 * editor for someone else's checkpoint. Reset puts you back on the model's own.
 */
export function TemplateEditor({ model, template, onTemplate, error }: Props) {
  const own = model.chat_template ?? "";
  const [draft, setDraft] = useState(template ?? own);

  // Follow the model when it changes, but never clobber an override the user is
  // in the middle of editing.
  useEffect(() => {
    if (template === null) setDraft(model.chat_template ?? "");
  }, [model.id, model.chat_template, template]);

  const overridden = template !== null;
  const dirty = draft !== own;

  return (
    <>
      <div className="stat-row">
        <div className="stat">
          <span className="stat-value mono" style={{ fontSize: 13, paddingTop: 3 }}>
            {overridden ? "override" : (model.chat_template_source ?? "none")}
          </span>
          <span className="stat-label">source</span>
        </div>
        <div className="stat">
          <span className="stat-value">{draft.length.toLocaleString()}</span>
          <span className="stat-label">chars</span>
        </div>
        <div className="spacer" />
        <div className="row" style={{ alignSelf: "flex-end" }}>
          <button
            className="primary tiny"
            onClick={() => onTemplate(draft)}
            disabled={overridden && template === draft}
          >
            Apply
          </button>
          <button
            className="ghost tiny"
            onClick={() => {
              setDraft(own);
              onTemplate(null);
            }}
            disabled={!overridden && !dirty}
          >
            Reset to model
          </button>
        </div>
      </div>

      {!model.chat_template && !overridden && (
        <div className="banner warn">
          <span>⚠</span>
          <div>
            This model ships no chat template. Write one here and hit Apply to render the
            conversation anyway.
          </div>
        </div>
      )}

      {error?.line != null && (
        <div className="banner bad">
          <span>✕</span>
          <div>
            <strong>Line {error.line}</strong>
            <div className="mono" style={{ fontSize: 12 }}>
              {error.message}
            </div>
          </div>
        </div>
      )}

      <textarea
        className="template-editor"
        value={draft}
        spellCheck={false}
        placeholder="{% for message in messages %}…{% endfor %}"
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={(e) => {
          // Ctrl/Cmd+Enter applies, so you can iterate without reaching for the mouse.
          if ((e.metaKey || e.ctrlKey) && e.key === "Enter") onTemplate(draft);
        }}
      />
      <div className="faint" style={{ fontSize: 12, marginTop: 6 }}>
        Rendered with the same Jinja environment transformers uses. ⌘/Ctrl+Enter to apply.
      </div>
    </>
  );
}
