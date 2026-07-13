import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  api,
  type Message,
  type ModelDetail,
  type ModelSummary,
  type RenderResponse,
} from "./lib/api";
import { Conversation } from "./components/Conversation";
import { Inspector } from "./components/Inspector";
import { ModelList } from "./components/ModelList";

const STARTER: Message[] = [
  { role: "system", content: "You are a helpful assistant." },
  { role: "user", content: "Hello!" },
];

/** Long enough that typing doesn't fire a render per keystroke; short enough to feel live. */
const RENDER_DEBOUNCE_MS = 250;

export default function App() {
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [roots, setRoots] = useState<string[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [model, setModel] = useState<ModelDetail | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [messages, setMessages] = useState<Message[]>(STARTER);
  const [addGenerationPrompt, setAddGenerationPrompt] = useState(true);
  const [tokenize, setTokenize] = useState(true);
  const [template, setTemplate] = useState<string | null>(null);

  const [render, setRender] = useState<RenderResponse | null>(null);
  const [renderError, setRenderError] = useState<ApiError | null>(null);
  const [pending, setPending] = useState(false);

  const [toast, setToast] = useState<string | null>(null);
  const notify = useCallback((message: string) => {
    setToast(message);
    window.setTimeout(() => setToast(null), 2200);
  }, []);

  // --- models -------------------------------------------------------------

  const load = useCallback(async (refresh: boolean) => {
    setRefreshing(true);
    try {
      const body = refresh ? await api.refreshModels() : await api.listModels();
      setModels(body.models);
      setRoots(body.roots);
      setLoadError(null);
      setSelectedId((current) => current ?? body.models[0]?.id ?? null);
    } catch (error) {
      setLoadError((error as Error).message);
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void load(false);
  }, [load]);

  useEffect(() => {
    if (!selectedId) return;
    let cancelled = false;
    // A different model means a different vocabulary, so the old override and the
    // old render no longer describe anything real.
    setTemplate(null);
    setRender(null);
    setRenderError(null);

    api
      .getModel(selectedId)
      .then((detail) => {
        if (!cancelled) setModel(detail);
      })
      .catch((error) => {
        if (!cancelled) setLoadError((error as Error).message);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedId]);

  // --- render -------------------------------------------------------------

  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!model) return;

    const timer = window.setTimeout(async () => {
      // Supersede any render still in flight: only the newest one is wanted, and
      // a GGUF tokenize takes about a second.
      abort.current?.abort();
      const controller = new AbortController();
      abort.current = controller;

      setPending(true);
      try {
        const result = await api.render(
          model.id,
          {
            messages,
            add_generation_prompt: addGenerationPrompt,
            template,
            tokenize,
          },
          controller.signal,
        );
        if (controller.signal.aborted) return;
        setRender(result);
        setRenderError(null);
      } catch (error) {
        if (controller.signal.aborted) return;
        // Keep the last good render on screen: a broken template mid-edit should
        // show its error, not blank the panel you are comparing against.
        setRenderError(
          error instanceof ApiError ? error : new ApiError(0, (error as Error).message),
        );
      } finally {
        if (!controller.signal.aborted) setPending(false);
      }
    }, RENDER_DEBOUNCE_MS);

    return () => window.clearTimeout(timer);
  }, [model, messages, addGenerationPrompt, template, tokenize]);

  if (loadError) {
    return (
      <div className="empty">
        <div className="error">{loadError}</div>
        <div className="faint">
          Start it with <code className="mono">llm-workshop serve</code>.
        </div>
        <button onClick={() => void load(false)}>Retry</button>
      </div>
    );
  }

  return (
    <div className="app">
      <ModelList
        models={models}
        selectedId={selectedId}
        onSelect={setSelectedId}
        onRefresh={() => void load(true)}
        refreshing={refreshing}
        roots={roots}
      />

      <Conversation
        messages={messages}
        onChange={setMessages}
        addGenerationPrompt={addGenerationPrompt}
        onAddGenerationPrompt={setAddGenerationPrompt}
        tokenize={tokenize}
        onTokenize={setTokenize}
        modelName={model?.name ?? null}
        onNotify={notify}
      />

      <Inspector
        model={model}
        render={render}
        error={renderError}
        pending={pending}
        template={template}
        onTemplate={setTemplate}
        onNotify={notify}
      />

      {toast && (
        <div
          style={{
            position: "fixed",
            bottom: 18,
            left: "50%",
            transform: "translateX(-50%)",
            background: "var(--bg-raised)",
            border: "1px solid var(--border-bright)",
            borderRadius: 8,
            padding: "8px 14px",
            fontSize: 13,
            zIndex: 10,
          }}
        >
          {toast}
        </div>
      )}
    </div>
  );
}
