// Sound policy: a reply chimes once on a successful idle, and never for an interrupt,
// an error, a tool step, a reload, or the same event twice.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createWatch, note, resetWatch } from "../src/notifyPolicy.ts";

const here = { selectedId: "s1", hidden: false, focused: true, mode: "all" };

function turn(watch, sid, id, finish, error, status = "idle") {
  const out = [];
  out.push(note(watch, { type: "message.created", data: { id, session_id: sid, role: "assistant" } }, here));
  out.push(note(watch, { type: "message.updated", data: { id, session_id: sid, finish, error } }, here));
  out.push(note(watch, { type: "session.status", data: { session_id: sid, status } }, here));
  return out;
}

test("a successful turn chimes once, on idle, not when the message finishes", () => {
  const w = createWatch();
  assert.equal(note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here), null);
  const [created, updated, idle] = turn(w, "s1", "m1", "stop", null);
  assert.equal(created, null);
  assert.equal(updated, null);
  assert.equal(idle, "reply-complete");
  assert.equal(note(w, { type: "session.status", data: { session_id: "s1", status: "idle" } }, here), null);
});

test("the same finished message does not chime again", () => {
  const w = createWatch();
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
  turn(w, "s1", "m1", "stop", null);
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
  const again = turn(w, "s1", "m1", "stop", null);
  assert.deepEqual(again, [null, null, null]);
});

test("a later successful turn still chimes", () => {
  const w = createWatch();
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
  turn(w, "s1", "m1", "stop", null);
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
  const [, , idle] = turn(w, "s1", "m2", "stop", null);
  assert.equal(idle, "reply-complete");
});

test("interrupt, error, and length do not chime", () => {
  for (const [finish, error] of [["interrupted", "interrupted by the user"], ["error", "boom"], ["stop", "boom"], ["length", null]]) {
    const w = createWatch();
    note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
    const [, , idle] = turn(w, "s1", "m", finish, error);
    assert.equal(idle, null, finish);
  }
});

test("a tool step does not chime, and the reply after it does", () => {
  const w = createWatch();
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
  note(w, { type: "message.created", data: { id: "m1", session_id: "s1", role: "assistant" } }, here);
  assert.equal(note(w, { type: "message.updated", data: { id: "m1", session_id: "s1", finish: "tool_calls" } }, here), null);
  assert.equal(note(w, { type: "part.updated", data: { session_id: "s1", tool: { state: "completed" } } }, here), null);
  assert.equal(note(w, { type: "session.status", data: { session_id: "s1", status: "idle" } }, here), null);
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
  const [, , idle] = turn(w, "s1", "m2", "stop", null);
  assert.equal(idle, "reply-complete");
});

test("an intermediate stop does not chime until the turn is actually idle", () => {
  const w = createWatch();
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
  turn(w, "s1", "m1", "stop", null, "busy");
  const [, , idle] = turn(w, "s1", "m2", "stop", null);
  assert.equal(idle, "reply-complete");
});

test("idle without a turn we saw start stays quiet (history, reconnect)", () => {
  const w = createWatch();
  note(w, { type: "message.created", data: { id: "m1", session_id: "s1", role: "assistant" } }, here);
  note(w, { type: "message.updated", data: { id: "m1", session_id: "s1", finish: "stop" } }, here);
  assert.equal(note(w, { type: "session.status", data: { session_id: "s1", status: "idle" } }, here), null);
});

test("a redirect drops the interrupted turn and chimes only for the new one", () => {
  const w = createWatch();
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
  const [, , cut] = turn(w, "s1", "m1", "interrupted", "interrupted by the user");
  assert.equal(cut, null);
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
  const [, , idle] = turn(w, "s1", "m2", "stop", null);
  assert.equal(idle, "reply-complete");
});

test("questions, proposals, and permissions each chime once", () => {
  const w = createWatch();
  const ask = (data) => note(w, { type: "session.status", data: { session_id: "s1", status: "waiting", ...data } }, here);
  assert.equal(ask({ question_id: "q1" }), "needs-input");
  assert.equal(ask({ question_id: "q1" }), null);
  assert.equal(ask({ permission_id: "p1" }), "needs-input");
  assert.equal(ask({ proposal_id: "r1" }), "needs-input");
  assert.equal(ask({}), null);
});

test("a waiting sound is not repeated when the turn later finishes", () => {
  const w = createWatch();
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
  assert.equal(note(w, { type: "session.status", data: { session_id: "s1", status: "waiting", question_id: "q1" } }, here), "needs-input");
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
  const [, , idle] = turn(w, "s1", "m1", "stop", null);
  assert.equal(idle, "reply-complete");
});

test("off stays quiet and does not play the same event after sounds are turned on", () => {
  const w = createWatch();
  const off = { ...here, mode: "off" };
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, off);
  note(w, { type: "message.created", data: { id: "m1", session_id: "s1", role: "assistant" } }, off);
  note(w, { type: "message.updated", data: { id: "m1", session_id: "s1", finish: "stop" } }, off);
  assert.equal(note(w, { type: "session.status", data: { session_id: "s1", status: "idle" } }, off), null);
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
  const [, , idle] = turn(w, "s1", "m1", "stop", null);
  assert.equal(idle, null);
});

test("background skips the chat on screen and plays for the others, a hidden tab, or an unfocused window", () => {
  const play = (ctx, sid) => {
    const w = createWatch();
    note(w, { type: "session.status", data: { session_id: sid, status: "busy" } }, ctx);
    note(w, { type: "message.created", data: { id: "m", session_id: sid, role: "assistant" } }, ctx);
    note(w, { type: "message.updated", data: { id: "m", session_id: sid, finish: "stop" } }, ctx);
    return note(w, { type: "session.status", data: { session_id: sid, status: "idle" } }, ctx);
  };
  const bg = { selectedId: "s1", hidden: false, focused: true, mode: "background" };
  assert.equal(play(bg, "s1"), null);
  assert.equal(play(bg, "s2"), "reply-complete");
  assert.equal(play({ ...bg, hidden: true }, "s1"), "reply-complete");
  assert.equal(play({ ...bg, focused: false }, "s1"), "reply-complete");
  assert.equal(play({ ...bg, selectedId: null }, "s1"), "reply-complete");
});

test("a compaction finish is not a reply", () => {
  const w = createWatch();
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
  note(w, { type: "message.created", data: { id: "c1", session_id: "s1", role: "compaction" } }, here);
  note(w, { type: "message.updated", data: { id: "c1", session_id: "s1", finish: "stop" } }, here);
  assert.equal(note(w, { type: "session.status", data: { session_id: "s1", status: "idle" } }, here), null);
});

test("a disconnect forgets the open turn, so a late idle does not chime", () => {
  const w = createWatch();
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
  note(w, { type: "message.created", data: { id: "m1", session_id: "s1", role: "assistant" } }, here);
  note(w, { type: "message.updated", data: { id: "m1", session_id: "s1", finish: "stop" } }, here);
  resetWatch(w);
  assert.equal(note(w, { type: "session.status", data: { session_id: "s1", status: "idle" } }, here), null);
});


test("a new assistant step cannot reuse an earlier successful finish", () => {
  const w = createWatch();
  note(w, { type: "session.status", data: { session_id: "s1", status: "busy" } }, here);
  turn(w, "s1", "m1", "stop", null, "busy");
  note(w, { type: "message.created", data: { id: "m2", session_id: "s1", role: "assistant" } }, here);
  note(w, { type: "message.updated", data: { id: "m2", session_id: "s1", finish: "tool_calls" } }, here);
  assert.equal(note(w, { type: "session.status", data: { session_id: "s1", status: "idle" } }, here), null);
});
