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

export function renderMarkdown(text: string, mine = false): string {
  const html = (mine ? person : agent).parse(text || "", { async: false }) as string;
  return DOMPurify.sanitize(html, { ADD_ATTR: ["target"] });
}
