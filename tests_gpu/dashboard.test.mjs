import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import dashboard from "../torch_gpu/static/dashboard.js";

const { clock, percent, pageGrid, interval, series, scaleMax, readChat } = dashboard;

test("static page has unique IDs and no inline executable content", () => {
  const html = readFileSync(new URL("../torch_gpu/static/index.html", import.meta.url), "utf8");
  const ids = [...html.matchAll(/ id="([^"]+)"/g)].map(m => m[1]);
  assert.equal(new Set(ids).size, ids.length);
  assert.doesNotMatch(html, /<script(?! src=)|<style|\son\w+=/i);
  const js = readFileSync(new URL("../torch_gpu/static/dashboard.js", import.meta.url), "utf8");
  for (const match of js.matchAll(/\$\("([^"]+)"\)/g))
    assert.ok(ids.includes(match[1]), "missing element " + match[1]);
  assert.doesNotMatch(js, /innerHTML|insertAdjacentHTML|document\.write/);
});

test("zero denominators and absent metrics are distinct from observed zeros", () => {
  assert.equal(percent(0, 0), null);
  assert.equal(percent(null, 50), null);
  assert.equal(percent(0, 50), 0);
  assert.equal(percent(35, 50), 70);
  assert.equal(clock(null), "—");
  assert.equal(clock(0), "00:00");
  assert.equal(clock(3900), "01:05:00");
});

test("page layouts fit the unzoomed area and cover every page", () => {
  for (const width of [273, 512, 801]) for (const count of [16, 17, 128, 512, 1024, 4096]) {
    let lastWidth = 0;
    for (const zoom of [1, 2, 4, 8]) {
      const { cols, rows, w, h } = pageGrid(count, width, 140, zoom);
      assert.ok(cols * rows >= count);
      assert.ok(cols * (rows - 1) < count);
      assert.ok(w >= lastWidth);
      lastWidth = w;
      assert.ok(Math.abs(w * cols - width) < 1e-6);
      if (zoom === 1) assert.ok(Math.abs(h * rows - 140) < 1e-6);
    }
  }
});

test("completed intervals stay frozen while queued or decoding intervals grow", () => {
  const base = {started:53, age_s:2};
  assert.deepEqual(interval({...base, state:"queued"}, 58), [53,58]);
  assert.deepEqual(interval({...base, state:"decoding"}, 60), [53,60]);
  assert.deepEqual(interval({...base, state:"cancelled"}, 60), [53,55]);
  assert.equal(interval({state:"done",started:53}, 60), null);
});

test("null values break the line and each filled area", () => {
  const points = [0,1,null,3,4].map((n,time) => ({time,n}));
  const {line,area} = series(points,"n",t=>t,n=>10-n);
  assert.equal(line,"M0 10L1 9M3 7L4 6");
  assert.equal(area,"M0 10L1 9L1 10H0ZM3 7L4 6L4 10H3Z");
  assert.ok(scaleMax([null,52,138.2]) >= 138.2);
  assert.equal(scaleMax([null,0]),1);
});

function bytes(text) {
  return new ReadableStream({
    start(c) {
      for (const byte of new TextEncoder().encode(text)) c.enqueue(Uint8Array.of(byte));
      c.close();
    }
  });
}

test("SSE reassembles split UTF-8, skips metadata, and preserves content as text", async () => {
  const chunks = [];
  const body = bytes(': comment\r\n\r\ndata: {"choices":[{"delta":{"role":"assistant"}}]}\n\n' +
    'data: {"choices":[{"delta":{"content":"<b>🌱</b>"}}]}\r\n\r\n' +
    'data: {"choices":[{"delta":{"content":" 中文"}}]}\n\ndata: [DONE]\n\n');
  await readChat(body, s => chunks.push(s));
  assert.deepEqual(chunks,["<b>🌱</b>"," 中文"]);
});

test("SSE exposes server errors and unexpected disconnects", async () => {
  await assert.rejects(readChat(bytes('data: {"error":{"message":"overloaded"}}\n\n'),()=>{}),/overloaded/);
  await assert.rejects(readChat(bytes("data: {}\n\n"),()=>{}),/completion marker/);
});
