import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  DEFAULT_LOAD,
  DEFAULT_SAMPLING,
  api,
  type Adapter,
  type Device,
  type LoadOptions,
  type Message,
  type ModelDetail,
  type ModelSummary,
  type RenderResponse,
  type RuntimeStatus,
  type Sampling,
} from "./lib/api";
import { Conversation } from "./components/Conversation";
import { Inspector } from "./components/Inspector";
import { ModelList } from "./components/ModelList";
import { RuntimeBar } from "./components/RuntimeBar";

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
  // The template's own variables (enable_thinking &c.) and the macros to stub out.
  // A key absent from `extra` is *undefined* to the template, not false.
  const [extra, setExtra] = useState<Record<string, unknown>>({});
  const [neutralize, setNeutralize] = useState<string[]>([]);

  const [render, setRender] = useState<RenderResponse | null>(null);
  const [renderError, setRenderError] = useState<ApiError | null>(null);
  const [pending, setPending] = useState(false);

  const [runtime, setRuntime] = useState<RuntimeStatus>({
    state: "idle",
    model_id: null,
    model_name: null,
    backend: null,
    detail: null,
    generating: false,
    placement: null,
    placement_reason: null,
    free_after_load: {},
    lora: null,
  });
  const [loadBusy, setLoadBusy] = useState(false);
  const [devices, setDevices] = useState<Device[]>([]);
  const [adapters, setAdapters] = useState<Adapter[]>([]);
  const [loadOptions, setLoadOptions] = useState<LoadOptions>(DEFAULT_LOAD);
  const [sampling, setSampling] = useState<Sampling>(DEFAULT_SAMPLING);
  const [generating, setGenerating] = useState(false);
  const [stats, setStats] = useState<string | null>(null);

  const [toast, setToast] = useState<string | null>(null);
  const notify = useCallback((message: string) => {
    setToast(message);
    window.setTimeout(() => setToast(null), 2600);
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
      // Adapters are rescanned server-side on a refresh; keep the picker in step.
      void api.adapters().then((a) => setAdapters(a.adapters)).catch(() => {});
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
    // A different model means a different vocabulary and a different template, so
    // the old override, the old knobs and the old render describe nothing real.
    setTemplate(null);
    setExtra({});
    setNeutralize([]);
    setRender(null);
    setRenderError(null);
    // A LoRA is trained against one base; a selection made for the last model does
    // not carry to this one.
    setLoadOptions((options) => ({ ...options, lora: null }));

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
            extra,
            neutralize,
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
  }, [model, messages, addGenerationPrompt, template, tokenize, extra, neutralize]);

  // --- runtime -------------------------------------------------------------

  useEffect(() => {
    void api.runtime().then(setRuntime).catch(() => {});
    void api.devices().then((body) => setDevices(body.devices)).catch(() => {});
  }, []);

  async function loadModel() {
    if (!model) return;
    setLoadBusy(true);
    notify(`Loading ${model.name}…`);
    try {
      const status = await api.load(model.id, loadOptions);
      setRuntime(status);
      notify(
        status.state === "ready"
          ? `${model.name}${status.lora ? ` +${status.lora}` : ""} ready on ${status.placement}`
          : (status.detail ?? "Load failed"),
      );
      // Free VRAM has moved; the picker should say so.
      void api.devices().then((body) => setDevices(body.devices)).catch(() => {});
    } catch (error) {
      notify((error as Error).message);
    } finally {
      setLoadBusy(false);
    }
  }

  async function unloadModel() {
    setLoadBusy(true);
    try {
      setRuntime(await api.unload());
      notify("Unloaded — VRAM released");
      void api.devices().then((body) => setDevices(body.devices)).catch(() => {});
    } finally {
      setLoadBusy(false);
    }
  }

  // --- generation ----------------------------------------------------------

  const generation = useRef<AbortController | null>(null);

  async function send() {
    if (!model || generating) return;

    // The assistant turn we are about to stream into. Appended up front so the
    // tokens have somewhere to land and the user sees it fill.
    const history = [...messages];
    setMessages([...history, { role: "assistant", content: "" }]);
    setGenerating(true);
    setStats(null);

    const controller = new AbortController();
    generation.current = controller;

    let text = "";
    try {
      for await (const event of api.chat(
        model.id,
        {
          messages: history,
          add_generation_prompt: true,
          template,
          // The same knobs the inspector rendered with — generating with different
          // ones would make the prompt on screen a lie.
          extra,
          neutralize,
          sampling,
        },
        controller.signal,
      )) {
        if (event.type === "token") {
          text += event.text;
          // Rewrite the last message in place rather than accumulating state per
          // token elsewhere: the conversation is the single source of truth, and
          // the inspector re-renders from it.
          setMessages([...history, { role: "assistant", content: text }]);
        } else if (event.type === "done") {
          setStats(
            `${event.tokens} tok · ${event.tokens_per_second} tok/s` +
              (event.stop_reason === "length" ? " · hit max_tokens" : "") +
              (event.stop_reason === "cancelled" ? " · stopped" : ""),
          );
        } else if (event.type === "error") {
          notify(event.message);
        }
      }
    } catch (error) {
      if (!controller.signal.aborted) notify((error as Error).message);
    } finally {
      generation.current = null;
      setGenerating(false);
      void api.runtime().then(setRuntime).catch(() => {});
    }
  }

  function stop() {
    // Tell the backend to stop sampling, then drop the stream. Aborting alone
    // would leave the model generating into a socket nobody is reading.
    void api.stop().catch(() => {});
    generation.current?.abort();
    generation.current = null;
    setGenerating(false);
  }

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

      <div className="pane">
        <RuntimeBar
          model={model}
          runtime={runtime}
          busy={loadBusy}
          devices={devices}
          adapters={adapters}
          options={loadOptions}
          onOptions={setLoadOptions}
          onLoad={() => void loadModel()}
          onUnload={() => void unloadModel()}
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
          sampling={sampling}
          onSampling={setSampling}
          onSend={() => void send()}
          onStop={stop}
          canSend={
            !!model && runtime.state === "ready" && runtime.model_id === model.id && !generating
          }
          generating={generating}
          stats={stats}
          variables={render?.variables ?? []}
          macros={render?.macros ?? []}
          extra={extra}
          onExtra={setExtra}
          neutralize={neutralize}
          onNeutralize={setNeutralize}
        />
      </div>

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
