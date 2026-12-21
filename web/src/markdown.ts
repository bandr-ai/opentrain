import DOMPurify from "dompurify";
import { Marked, Tokens } from "marked";
import hljs from "highlight.js/lib/core";
import bash from "highlight.js/lib/languages/bash";
import diff from "highlight.js/lib/languages/diff";
import ini from "highlight.js/lib/languages/ini";
import javascript from "highlight.js/lib/languages/javascript";
import json from "highlight.js/lib/languages/json";
import markdown from "highlight.js/lib/languages/markdown";
import python from "highlight.js/lib/languages/python";
import sql from "highlight.js/lib/languages/sql";
import typescript from "highlight.js/lib/languages/typescript";
import xml from "highlight.js/lib/languages/xml";
import yaml from "highlight.js/lib/languages/yaml";

// Markdown as the chat shows it: GitHub-flavoured, sanitised, fenced code highlighted in the languages a training
// project writes (Python, shell, configs, data), each block with its language and a copy button.

hljs.registerLanguage("bash", bash);
hljs.registerLanguage("diff", diff);
hljs.registerLanguage("ini", ini);
hljs.registerLanguage("javascript", javascript);
hljs.registerLanguage("json", json);
hljs.registerLanguage("markdown", markdown);
hljs.registerLanguage("python", python);
hljs.registerLanguage("sql", sql);
hljs.registerLanguage("typescript", typescript);
hljs.registerLanguage("xml", xml);
hljs.registerLanguage("yaml", yaml);
hljs.registerAliases(["sh", "shell", "zsh", "console"], { languageName: "bash" });
hljs.registerAliases(["toml", "cfg", "conf"], { languageName: "ini" });
hljs.registerAliases(["jsonl", "jsonc"], { languageName: "json" });
hljs.registerAliases(["py"], { languageName: "python" });
hljs.registerAliases(["ts", "tsx"], { languageName: "typescript" });
hljs.registerAliases(["js", "jsx", "mjs"], { languageName: "javascript" });
hljs.registerAliases(["html", "svg"], { languageName: "xml" });
hljs.registerAliases(["yml"], { languageName: "yaml" });
hljs.registerAliases(["md"], { languageName: "markdown" });
hljs.registerAliases(["patch"], { languageName: "diff" });

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

function code({ text, lang }: Tokens.Code): string {
  const name = (lang || "").trim().split(/\s+/)[0].toLowerCase();
  const known = name && hljs.getLanguage(name) ? name : "";
  let body = esc(text);
  if (known) {
    try { body = hljs.highlight(text, { language: known, ignoreIllegals: true }).value; } catch { /* plain */ }
  }
  return `<div class="md-code"><div class="md-code-h"><span>${esc(name || "text")}</span>`
    + `<button type="button" class="md-copy" aria-label="Copy the code">Copy</button></div>`
    + `<pre><code class="hljs${known ? ` language-${known}` : ""}">${body}</code></pre></div>`;
}

/** The agent's words: its HTML passes (sanitised) as it always has. */
const agent = new Marked({ gfm: true, breaks: false, renderer: { code } });
/** A person's own message: line breaks as typed, and tags they type (`<model>`) shown as written, not eaten. */
const person = new Marked({ gfm: true, breaks: true, renderer: { code, html: ({ text }) => esc(text) } });

// links to other sites open in a new tab, so a click never leaves the chat
DOMPurify.addHook("afterSanitizeAttributes", (node) => {
  if (node.tagName === "A" && /^https?:/i.test(node.getAttribute("href") || "")) {
    node.setAttribute("target", "_blank");
    node.setAttribute("rel", "noreferrer noopener");
  }
});

/** A passage the person cited, as it shows in their message: a chip where they put it. */
export type CiteRef = { text: string; comment: string };

const GLYPH = '<svg class="cite-glyph" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
  + 'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 7h5v5c0 3-1.6 5-4.5 5.5"/><path d="M14 7h5v5c0 3-1.6 5-4.5 5.5"/></svg>';

function chip(c: CiteRef): string {
  const title = c.comment ? `${c.text}\n\n${c.comment}` : c.text;
  return `<span class="cite-chip" title="${esc(title)}">${GLYPH}<span class="cite-chip-t">${esc(c.text.replace(/\s+/g, " "))}</span>`
    + (c.comment ? `<span class="cite-chip-c">${esc(c.comment)}</span>` : "") + "</span>";
}

/** `mine`: the person's own message. `cites`: the passages it cited, each shown as a chip at its [quote N]
 *  (and at the start, any the words never place). */
export function renderMarkdown(text: string, mine = false, cites: CiteRef[] = []): string {
  const placed = new Set<number>();
  // markers outside code only (inside code they are just text); the sentinel can't come from the message itself
  // fenced code (``` or longer, ~~~) and inline code (any run of backticks) are left alone
  const src = !cites.length ? text || "" : (text || "").replace(/\u2063/g, "").replace(
    /(`{3,}|~{3,})[\s\S]*?(?:\1|$)|(`+)[^\n]*?\2|\[quote (\d+)\]/g,
    (m, _fence, _tick, n?: string) => {
      const i = n ? Number(n) - 1 : -1;
      if (!n || !cites[i]) return m;
      placed.add(i);
      return `\u2063CITE${i}\u2063`;
    });
  let html = DOMPurify.sanitize((mine ? person : agent).parse(src, { async: false }) as string, { ADD_ATTR: ["target"] });
  if (cites.length) {
    // the chips go in after sanitising: they are built here from escaped text, nothing of the message's own HTML
    html = html.replace(/\u2063CITE(\d+)\u2063/g, (m, n: string) => (cites[Number(n)] ? chip(cites[Number(n)]) : ""));
    const loose = cites.filter((_, i) => !placed.has(i));
    if (loose.length) html = `<p class="cite-loose">${loose.map(chip).join(" ")}</p>` + html;
  }
  return html;
}
