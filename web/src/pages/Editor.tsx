import { forwardRef, JSX, useEffect, useImperativeHandle, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { LexicalComposer } from "@lexical/react/LexicalComposer";
import { useLexicalComposerContext } from "@lexical/react/LexicalComposerContext";
import { ContentEditable } from "@lexical/react/LexicalContentEditable";
import { EditorRefPlugin } from "@lexical/react/LexicalEditorRefPlugin";
import { LexicalErrorBoundary } from "@lexical/react/LexicalErrorBoundary";
import { HistoryPlugin } from "@lexical/react/LexicalHistoryPlugin";
import { LinkPlugin } from "@lexical/react/LexicalLinkPlugin";
import { ListPlugin } from "@lexical/react/LexicalListPlugin";
import { MarkdownShortcutPlugin } from "@lexical/react/LexicalMarkdownShortcutPlugin";
import { OnChangePlugin } from "@lexical/react/LexicalOnChangePlugin";
import { RichTextPlugin } from "@lexical/react/LexicalRichTextPlugin";
import { CodeHighlightNode, CodeNode } from "@lexical/code";
import { AutoLinkNode, LinkNode } from "@lexical/link";
import { ListItemNode, ListNode } from "@lexical/list";
import { $convertFromMarkdownString, $convertToMarkdownString, $generateNodesFromMarkdownString, TextMatchTransformer, TRANSFORMERS } from "@lexical/markdown";
import { HeadingNode, QuoteNode } from "@lexical/rich-text";
import { $dfs } from "@lexical/utils";
import {
  $createTextNode, $getNodeByKey, $getRoot, $getSelection, $insertNodes, $isRangeSelection, COMMAND_PRIORITY_HIGH,
  DecoratorNode, INSERT_PARAGRAPH_COMMAND, KEY_DOWN_COMMAND, LexicalEditor, LexicalNode, NodeKey, PASTE_COMMAND,
  SerializedLexicalNode, Spread,
} from "lexical";
import { Cite, CiteGlyph, CommentBox } from "./Cite";

// The chat box: Markdown takes shape as you type it (`> ` a quote, `**bold**`, ``` a code block, `- ` a list), and a
// citation of the agent's words sits in the text as a chip where you put it. What goes out is Markdown again, each
// chip a [quote N] marker.

// ------------------------------------------------------------------ a citation in the text

type SerializedCite = Spread<{ cite: Cite }, SerializedLexicalNode>;

export class CiteNode extends DecoratorNode<JSX.Element> {
  __cite: Cite;
  static getType() { return "cite"; }
  static clone(n: CiteNode) { return new CiteNode(n.__cite, n.__key); }
  static importJSON(j: SerializedCite) { return new CiteNode(j.cite); }
  constructor(cite: Cite, key?: NodeKey) { super(key); this.__cite = cite; }
  exportJSON(): SerializedCite { return { ...super.exportJSON(), type: "cite", version: 1, cite: this.__cite }; }
  createDOM() { const s = document.createElement("span"); s.className = "cite-node"; return s; }
  updateDOM() { return false; }
  isInline() { return true; }
  getTextContent() { return "[quote]"; }
  setComment(comment: string) { const w = this.getWritable(); w.__cite = { ...w.__cite, comment }; }
  decorate() { return <CiteChip nodeKey={this.__key} cite={this.__cite} />; }
}

const $isCiteNode = (n: LexicalNode | null | undefined): n is CiteNode => n instanceof CiteNode;

/** The chip in the box: the passage (and its comment), a pencil to change the comment, × to take it out. */
function CiteChip({ nodeKey, cite }: { nodeKey: NodeKey; cite: Cite }) {
  const [editor] = useLexicalComposerContext();
  const [edit, setEdit] = useState<{ left: number; bottom: number } | null>(null);
  const me = useRef<HTMLSpanElement>(null);
  const update = (fn: (n: CiteNode) => void) => editor.update(() => {
    const n = $getNodeByKey(nodeKey);
    if ($isCiteNode(n)) fn(n);
  });
  const open = () => {
    const r = me.current?.getBoundingClientRect();
    if (r) setEdit({ left: Math.max(8, Math.min(r.left, window.innerWidth - 368)), bottom: window.innerHeight - r.top + 8 });
  };
  return (
    <span ref={me} className="cite-chip" title={cite.comment ? `${cite.text}\n\n${cite.comment}` : cite.text} contentEditable={false}>
      <CiteGlyph size={13} />
      <span className="cite-chip-t">{cite.text.replace(/\s+/g, " ")}</span>
      {cite.comment && <span className="cite-chip-c">{cite.comment}</span>}
      <button type="button" aria-label={cite.comment ? "Change the comment" : "Add a comment"} onMouseDown={(e) => e.preventDefault()} onClick={open}>
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"
          strokeLinejoin="round" aria-hidden="true"><path d="M12 20h9" /><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z" /></svg>
      </button>
      <button type="button" aria-label="Remove the citation" onMouseDown={(e) => e.preventDefault()}
        onClick={() => update((n) => n.remove())}>×</button>
      {edit && createPortal(
        <div className="cite-float" style={{ left: edit.left, bottom: edit.bottom, width: 360 }}>
          <CommentBox initial={cite.comment} onCancel={() => { setEdit(null); editor.focus(); }}
            onSave={(c) => { update((n) => n.setComment(c.trim())); setEdit(null); editor.focus(); }} />
        </div>,
        document.body,
      )}
    </span>
  );
}

// exported as a placeholder carrying the node's key; the message numbers them in order ([quote 1], [quote 2], …)
const CITE: TextMatchTransformer = {
  dependencies: [CiteNode],
  export: (node) => ($isCiteNode(node) ? `[[cite:${node.getKey()}]]` : null),
  importRegExp: /\[\[cite:(\w+)\]\]/,
  regExp: /\[\[cite:(\w+)\]\]$/,
  replace: () => {},
  type: "text-match",
};

function $message(): { md: string; cites: Cite[] } {
  const byKey = new Map<string, Cite>();
  for (const { node } of $dfs()) if ($isCiteNode(node)) byKey.set(node.getKey(), node.__cite);
  const cites: Cite[] = [];
  const md = $convertToMarkdownString([...TRANSFORMERS, CITE]).replace(/\[\[cite:(\w+)\]\]/g, (_, k: string) => {
    const c = byKey.get(k);
    if (!c) return "";
    cites.push(c);
    return `[quote ${cites.length}]`;
  });
  return { md, cites };
}

// ------------------------------------------------------------------ the editor

export type EditorHandle = {
  /** Replace what is in the box with this Markdown; gives back the box's text as it now reads. */
  set(md: string): string;
  /** What the box holds: Markdown with [quote N] markers, and the passages they stand for. */
  value(): { md: string; cites: Cite[] };
  /** Add this Markdown below what is in the box (citations stay); gives back the box's text. */
  append(md: string): string;
  /** Put a citation at the cursor (the end when the box has none). */
  cite(c: Cite): void;
  focusEnd(): void;
};

const THEME = {
  paragraph: "ed-p", quote: "ed-quote", code: "ed-code", link: "ed-a",
  heading: { h1: "ed-h", h2: "ed-h", h3: "ed-h", h4: "ed-h", h5: "ed-h", h6: "ed-h" },
  list: { ul: "ed-ul", ol: "ed-ol", listitem: "ed-li", nested: { listitem: "ed-li-n" } },
  text: { bold: "ed-b", italic: "ed-i", code: "ed-ic", strikethrough: "ed-s", underline: "ed-u" },
};

/** Keys the box hands to its owner first (send, slash commands); true when the owner took the key. */
type OnKey = (e: KeyboardEvent) => boolean;

function Keys({ onKey, onFiles }: { onKey: OnKey; onFiles: (f: File[]) => void }) {
  const [editor] = useLexicalComposerContext();
  const key = useRef(onKey), files = useRef(onFiles);
  key.current = onKey;
  files.current = onFiles;
  useEffect(() => {
    const k = editor.registerCommand(KEY_DOWN_COMMAND, (e) => {
      if (key.current(e)) { e.preventDefault(); return true; }
      if (e.key === "Enter" && e.shiftKey && !e.isComposing) {
        // a new line is a new block, so `> `, `- ` and ``` work on it too
        e.preventDefault();
        editor.dispatchCommand(INSERT_PARAGRAPH_COMMAND, undefined);
        return true;
      }
      return false;
    }, COMMAND_PRIORITY_HIGH);
    const p = editor.registerCommand(PASTE_COMMAND, (e) => {
      const list = e instanceof ClipboardEvent ? [...(e.clipboardData?.files || [])] : [];
      if (!list.length) return false; // text pastes as text
      e.preventDefault();
      files.current(list);
      return true;
    }, COMMAND_PRIORITY_HIGH);
    return () => { k(); p(); };
  }, [editor]);
  return null;
}

export const MdEditor = forwardRef<EditorHandle, {
  id?: string; placeholder?: string; onChange: (md: string, cites: number) => void; onKey: OnKey; onFiles: (f: File[]) => void;
}>(function MdEditor({ id, placeholder, onChange, onKey, onFiles }, ref) {
  const editor = useRef<LexicalEditor | null>(null);
  const change = useRef(onChange);
  change.current = onChange;
  const read = () => editor.current?.getEditorState().read($message) ?? { md: "", cites: [] };
  const focusEnd = () => {
    const ed = editor.current;
    if (!ed) return;
    ed.update(() => { $getRoot().selectEnd(); }, { discrete: true });
    ed.focus();
  };
  useImperativeHandle(ref, () => ({
    set(md) {
      editor.current?.update(() => {
        $getRoot().clear();
        if (md) $convertFromMarkdownString(md, TRANSFORMERS);
        $getRoot().selectEnd();
      }, { discrete: true });
      return read().md;
    },
    append(md) {
      editor.current?.update(() => {
        $getRoot().append(...$generateNodesFromMarkdownString(md, TRANSFORMERS));
        $getRoot().selectEnd();
      }, { discrete: true });
      return read().md;
    },
    value: read,
    cite(c) {
      const ed = editor.current;
      if (!ed) return;
      ed.update(() => {
        let sel = $getSelection();
        if (!$isRangeSelection(sel)) { $getRoot().selectEnd(); sel = $getSelection(); }
        // a space between the chip and a word it would touch
        const a = $isRangeSelection(sel) ? sel.anchor : null;
        const prev = a && a.type === "text" ? a.getNode().getTextContent().slice(0, a.offset) : "";
        $insertNodes([...(prev && !/\s$/.test(prev) ? [$createTextNode(" ")] : []), new CiteNode(c), $createTextNode(" ")]);
      }, { discrete: true });
      ed.focus();
    },
    focusEnd,
  }));
  return (
    <LexicalComposer initialConfig={{
      namespace: "opentrain-composer", theme: THEME, onError: (e: Error) => { console.error(e); },
      nodes: [HeadingNode, QuoteNode, ListNode, ListItemNode, CodeNode, CodeHighlightNode, LinkNode, AutoLinkNode, CiteNode],
    }}>
      <div className="ed-wrap">
        <RichTextPlugin
          contentEditable={<ContentEditable id={id} className="ed" aria-label="Message" aria-placeholder={placeholder || ""}
            placeholder={<div className="ed-ph">{placeholder}</div>} />}
          ErrorBoundary={LexicalErrorBoundary} />
      </div>
      <HistoryPlugin />
      <ListPlugin />
      <LinkPlugin />
      <MarkdownShortcutPlugin transformers={TRANSFORMERS} />
      <OnChangePlugin ignoreSelectionChange onChange={(state) => {
        const { md, cites } = state.read($message);
        change.current(md, cites.length);
      }} />
      <EditorRefPlugin editorRef={editor} />
      <Keys onKey={onKey} onFiles={onFiles} />
    </LexicalComposer>
  );
});
