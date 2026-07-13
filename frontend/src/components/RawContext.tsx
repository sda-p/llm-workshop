import { useMemo } from "react";
import type { RenderResponse } from "../lib/api";
import { buildSegments } from "../lib/segments";

interface Props {
  render: RenderResponse;
  showTokens: boolean;
  hoveredToken: number | null;
  onHoverToken: (index: number | null) => void;
}

/**
 * The rendered context, verbatim, with the format tags marked.
 *
 * With tokens shown, each token is drawn as its own box over the same offsets —
 * which is what makes a shredded tag legible: `<|begin_system|>` stops being one
 * orange box and becomes six.
 */
export function RawContext({ render, showTokens, hoveredToken, onHoverToken }: Props) {
  const tokens = render.tokenization?.aligned ? render.tokenization.tokens : null;

  const segments = useMemo(
    () => buildSegments(render.text, render.tags, showTokens ? tokens : null),
    [render.text, render.tags, showTokens, tokens],
  );

  return (
    <div className="context">
      {segments.map((segment, i) => {
        if (segment.token) {
          const classes = [
            "tok",
            segment.token.special ? "special" : "",
            segment.tag === "unknown" ? "in-unknown" : "",
            // A media placeholder is not really made of these tokens — the
            // backend swaps it for embeddings. Colour it as what it is.
            segment.tag === "media" ? "in-media" : "",
            hoveredToken === segment.tokenIndex ? "hot" : "",
          ]
            .filter(Boolean)
            .join(" ");
          return (
            <span
              key={i}
              className={classes}
              title={`id ${segment.token.id}${segment.token.special ? " (special)" : ""}`}
              onMouseEnter={() => onHoverToken(segment.tokenIndex ?? null)}
              onMouseLeave={() => onHoverToken(null)}
            >
              {segment.text}
            </span>
          );
        }

        if (segment.tag) {
          return (
            <span key={i} className={`tag ${segment.tag}`}>
              {segment.text}
            </span>
          );
        }

        return <span key={i}>{segment.text}</span>;
      })}
    </div>
  );
}
