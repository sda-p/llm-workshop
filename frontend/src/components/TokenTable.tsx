import type { Tokenization } from "../lib/api";
import { copyToClipboard } from "../lib/export";

/** Past this many rows the table stops being useful and starts being slow. */
const MAX_ROWS = 4000;

interface Props {
  tokenization: Tokenization | null;
  hoveredToken: number | null;
  onHoverToken: (index: number | null) => void;
  onNotify: (message: string) => void;
}

/** Render whitespace visibly — a piece that is a bare newline must not look empty. */
function visible(piece: string): string {
  return piece.replace(/\n/g, "\\n").replace(/\t/g, "\\t").replace(/\r/g, "\\r");
}

export function TokenTable({ tokenization, hoveredToken, onHoverToken, onNotify }: Props) {
  if (!tokenization) {
    return (
      <div className="empty">
        <div>Tokenization is off.</div>
        <div className="faint" style={{ fontSize: 12 }}>
          Enable <strong>tokenize</strong> under the conversation to see token IDs.
        </div>
      </div>
    );
  }

  const { tokens } = tokenization;
  const shown = tokens.slice(0, MAX_ROWS);

  async function copyIds() {
    const ok = await copyToClipboard(JSON.stringify(tokens.map((t) => t.id)));
    onNotify(ok ? `Copied ${tokens.length} token IDs` : "Could not access the clipboard");
  }

  return (
    <>
      <div className="stat-row">
        <div className="stat">
          <span className="stat-value">{tokenization.count.toLocaleString()}</span>
          <span className="stat-label">tokens</span>
        </div>
        <div className="stat">
          <span className="stat-value">{tokens.filter((t) => t.special).length}</span>
          <span className="stat-label">special</span>
        </div>
        <div className="stat">
          <span className="stat-value mono" style={{ fontSize: 13, paddingTop: 3 }}>
            {tokenization.backend}
          </span>
          <span className="stat-label">tokenizer</span>
        </div>
        <div className="spacer" />
        <button className="ghost tiny" style={{ alignSelf: "flex-end" }} onClick={copyIds}>
          Copy IDs
        </button>
      </div>

      {!tokenization.aligned && (
        <div className="banner warn">
          <span>⚠</span>
          <div>
            This tokenizer did not return offsets, so tokens can't be lined up against the text.
            IDs and pieces are still exact.
          </div>
        </div>
      )}

      <table className="token-table">
        <thead>
          <tr>
            <th style={{ width: 50 }}>#</th>
            <th style={{ width: 80 }}>id</th>
            <th>piece</th>
            <th style={{ width: 90 }}>span</th>
          </tr>
        </thead>
        <tbody>
          {shown.map((token, index) => (
            <tr
              key={index}
              className={token.special ? "special" : ""}
              style={hoveredToken === index ? { background: "var(--bg-raised)" } : undefined}
              onMouseEnter={() => onHoverToken(index)}
              onMouseLeave={() => onHoverToken(null)}
            >
              <td className="idx">{index}</td>
              <td>{token.id}</td>
              <td className="piece">{visible(token.piece)}</td>
              <td className="idx">
                {token.start != null ? `${token.start}–${token.end}` : "—"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      {tokens.length > MAX_ROWS && (
        <div className="faint" style={{ padding: "8px 0", fontSize: 12 }}>
          Showing the first {MAX_ROWS.toLocaleString()} of {tokens.length.toLocaleString()} tokens.
          Use <strong>Copy IDs</strong> for the full list.
        </div>
      )}
    </>
  );
}
