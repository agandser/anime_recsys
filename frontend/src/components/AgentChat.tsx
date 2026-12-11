import { useEffect, useRef, useState } from "react";
import { api, type LlmKey } from "../api";
import type { AgentReply, Anime, Health, Profile } from "../types";
import { AnimeCard } from "./AnimeCard";

// OpenAI-compatible providers the server accepts a visitor's key for (/health → byok)
const PROVIDERS: { label: string; url: string; model: string }[] = [
  { label: "OpenAI", url: "https://api.openai.com/v1", model: "gpt-4.1-mini" },
  { label: "OpenRouter", url: "https://openrouter.ai/api/v1", model: "openai/gpt-4.1-mini" },
  { label: "DeepSeek", url: "https://api.deepseek.com/v1", model: "deepseek-chat" },
  { label: "Groq", url: "https://api.groq.com/openai/v1", model: "llama-3.3-70b-versatile" },
  { label: "Mistral", url: "https://api.mistral.ai/v1", model: "mistral-small-latest" },
  { label: "VseLLM", url: "https://api.vsellm.ru/v1", model: "anthropic/claude-haiku-4.5" },
];

const KEY_STORE = "anime-recsys.llm-key"; // sessionStorage: gone when the tab closes

const EXAMPLES = [
  "Хочу что-то тихое и меланхоличное, как дождливый вечер, но чтобы в конце стало тепло",
  "Что-нибудь бодрое на вечер, короткое, без драмы",
  "Посоветуй мрачное, но не жестокое, чтобы думать после финала",
];

const TOOL_LABEL: Record<string, string> = {
  search_by_mood: "поиск по настроению",
  similar_to: "похожие",
  recommend_for_user: "лента",
  score_for_user: "личный скор",
  get_details: "детали",
};

type Turn =
  | { role: "user"; content: string }
  | { role: "assistant"; content: string; reply?: AgentReply };

function loadKey(): LlmKey {
  try {
    return JSON.parse(sessionStorage.getItem(KEY_STORE) ?? "null") ?? emptyKey();
  } catch {
    return emptyKey();
  }
}

function emptyKey(): LlmKey {
  return { key: "", baseUrl: PROVIDERS[0].url, model: PROVIDERS[0].model };
}

interface Props {
  hidden: boolean;
  health: Health | null;
  profile: Profile;
  includeAdult: boolean;
  onOpen: (anime: Anime) => void;
}

export function AgentChat({ hidden, health, profile, includeAdult, onOpen }: Props) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState(EXAMPLES[0]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [llmKey, setLlmKey] = useState<LlmKey>(loadKey);
  const [showKey, setShowKey] = useState(false);
  const bottom = useRef<HTMLDivElement>(null);

  const providers = PROVIDERS.filter((p) => health?.byok?.includes(p.url));
  const serverLlm = !!health?.llm;
  const ownKey = llmKey.key.trim().length > 0;

  useEffect(() => {
    sessionStorage.setItem(KEY_STORE, JSON.stringify(llmKey));
  }, [llmKey]);
  // braces matter: newer browsers return a Promise from scrollIntoView, and an effect
  // must return nothing or a cleanup function
  useEffect(() => {
    if (turns.length) bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns, busy]);

  const send = () => {
    const text = draft.trim();
    if (text.length < 2 || busy) return;
    const history: Turn[] = [...turns, { role: "user", content: text }];
    setTurns(history);
    setDraft("");
    setBusy(true);
    setError(null);
    api
      .agent(history.map(({ role, content }) => ({ role, content })), profile, includeAdult,
        ownKey ? llmKey : null)
      .then((reply) => setTurns([...history, { role: "assistant", content: reply.message, reply }]))
      .catch((e: Error) => {
        setError(e.message.startsWith("502")
          ? `Провайдер LLM отказал: проверьте ключ, баланс и название модели (${e.message})`
          : e.message);
        setTurns(turns);          // the failed message goes back to the input
        setDraft(text);
      })
      .finally(() => setBusy(false));
  };

  const pickProvider = (url: string) => {
    const p = PROVIDERS.find((x) => x.url === url);
    setLlmKey((k) => ({ ...k, baseUrl: url, model: p?.model ?? k.model }));
  };

  return (
    <section className="agent" hidden={hidden}>
      <div className="panel agent-intro">
        <p>
          Опишите настроение, а не сюжет. LLM сама решает, какие модели вызвать: поиск по
          описаниям, похожие, вашу ленту, личный скор. Ответ собирается только из тайтлов,
          которые вернули модели.
        </p>
        <div className="agent-llm">
          <span className={`chip small ${ownKey || serverLlm ? "llm" : "rules"}`}>
            {ownKey ? "ваш ключ" : serverLlm ? "LLM сервера" : "без LLM: обычный поиск"}
          </span>
          {providers.length > 0 && (
            <button className="link" onClick={() => setShowKey((v) => !v)}>
              {showKey ? "скрыть" : ownKey ? "ключ API" : "подключить свой ключ"}
            </button>
          )}
        </div>
        {showKey && (
          <div className="agent-key">
            <select value={llmKey.baseUrl} onChange={(e) => pickProvider(e.target.value)}>
              {providers.map((p) => <option key={p.url} value={p.url}>{p.label}</option>)}
            </select>
            <input value={llmKey.model} placeholder="модель" spellCheck={false}
              onChange={(e) => setLlmKey((k) => ({ ...k, model: e.target.value }))} />
            <input type="password" value={llmKey.key} placeholder="ключ API" autoComplete="off"
              onChange={(e) => setLlmKey((k) => ({ ...k, key: e.target.value }))} />
            <p className="muted small">
              Ключ уходит только в заголовке запроса к агенту, сервер его не хранит и не пишет в
              логи. В браузере он живёт до закрытия вкладки. Модель должна уметь function calling.
            </p>
          </div>
        )}
      </div>

      <div className="chat">
        {turns.length === 0 && (
          <div className="examples">
            {EXAMPLES.map((q) => (
              <button key={q} className="chip small" onClick={() => setDraft(q)}>{q}</button>
            ))}
          </div>
        )}
        {turns.map((t, i) =>
          t.role === "user" ? (
            <div key={i} className="msg user">{t.content}</div>
          ) : (
            <div key={i} className="msg bot">
              <p>{t.content}</p>
              {t.reply && t.reply.steps.length > 0 && (
                <div className="steps" title="вызовы наших моделей">
                  {t.reply.steps.map((s, j) => (
                    <span key={j} className="chip small text">
                      {TOOL_LABEL[s.tool] ?? s.tool} → {s.n_results}
                    </span>
                  ))}
                  <span className="muted small">{(t.reply.latency_ms / 1000).toFixed(1)} с</span>
                </div>
              )}
              {t.reply && t.reply.items.length > 0 && (
                <div className="grid">
                  {t.reply.items.map((a, j) => (
                    <AnimeCard key={a.anime_id} rank={j} userRating={profile[a.anime_id]?.rating}
                      anime={{ ...a, explanation: a.why ?? a.explanation }} onOpen={onOpen} />
                  ))}
                </div>
              )}
            </div>
          ),
        )}
        {busy && <div className="msg bot muted">думаю… <span className="spinner" /></div>}
        {error && <div className="error">{error}</div>}
        <div ref={bottom} />
      </div>

      <div className="panel chat-input">
        <textarea value={draft} rows={2} onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && (e.preventDefault(), send())}
          placeholder="Например: хочу что-то уютное на один вечер" maxLength={2000} />
        <div className="ask-row">
          {turns.length > 0 && (
            <button className="link" onClick={() => setTurns([])} disabled={busy}>
              новый диалог
            </button>
          )}
          <button className="primary" onClick={send} disabled={busy || draft.trim().length < 2}>
            Отправить
          </button>
        </div>
      </div>
    </section>
  );
}
