"use strict";

// Pure functions shared with the dependency-free Node tests.
const finite = Number.isFinite;
const clamp = (n, min, max) => Math.min(max, Math.max(min, n));
const format = (n, digits = 0) => finite(n)
  ? n.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits }) : "—";
const unit = (n, suffix, digits = 0) => finite(n) ? format(n, digits) + suffix : "—";
const percent = (used, total) => finite(used) && total > 0 ? used / total * 100 : null;
const ms = n => unit(n, " ms", n < 100 ? 1 : 0);
const pad = n => String(n).padStart(2, "0");
function clock(seconds, hours = false) {
  if (!finite(seconds)) return "—";
  seconds = Math.floor(Math.max(0, seconds));
  return [ ...(hours || seconds >= 3600 ? [Math.floor(seconds / 3600)] : []),
    Math.floor(seconds / 60) % 60, seconds % 60 ].map(pad).join(":");
}
const liveStates = new Set(["queued", "prefill", "decoding"]);
const pageTypes = {
  private: ["Private", "#ff8548"], active: ["Active", "#efbc58"],
  shared: ["Shared", "#54cebd"], cached: ["Cached", "#b8a4f3"],
  free: ["Free", "#353b41"], unknown: ["Unknown", "#79808a"]
};
const pageType = p => Object.hasOwn(pageTypes, p) ? p : "unknown";

function pageGrid(count, width, height, zoom) {
  let cols = clamp(Math.round(Math.sqrt(count * width / height) / zoom), 1, count);
  // Prefer full rows over placing just a few pages on the last line.
  if (zoom === 1) {
    const target = cols;
    const cost = n => Math.abs(n-target)/target + ((n-count%n)%n)/n * .23;
    for (let n = Math.max(1,Math.floor(target*.8)); n <= Math.min(count,target*1.2); n++)
      if (cost(n) < cost(cols)) cols = n;
  }
  const rows = Math.ceil(count / cols);
  return { cols, rows, w:width / cols, h:zoom === 1 ? height / rows : width / cols };
}

function interval(request, now) {
  const start = request.started;
  if (!finite(start)) return null;
  if (liveStates.has(request.state)) return [start, now];
  return finite(request.age_s) ? [start, Math.min(now, start + request.age_s)] : null;
}

// Do not invent missing samples or connect across unavailable readings.
function series(points, key, x, y) {
  let line = "", area = "", from = null, to;
  const finish = () => {
    if (from !== null) area += "L" + to + " " + y(0) + "H" + from + "Z";
    from = null;
  };
  for (const point of points) {
    if (!finite(point[key])) { finish(); continue; }
    to = x(point.time);
    const command = (from === null ? "M" : "L") + to + " " + y(point[key]);
    if (from === null) from = to;
    line += command;
    area += command;
  }
  finish();
  return { line, area };
}

function scaleMax(values) {
  const peak = Math.max(0, ...values.filter(finite));
  if (!peak) return 1;
  const decade = 10 ** Math.floor(Math.log10(peak));
  return Math.ceil(peak / decade * 2) / 2 * decade;
}

// OpenAI streaming uses SSE events which may span arbitrary UTF-8 chunks.
async function readChat(body, onText) {
  if (!body) throw Error("Missing response stream");
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      pending += decoder.decode(value, { stream:!done });
      const events = pending.split(/\r?\n\r?\n/);
      pending = done ? "" : events.pop();
      for (const event of events) {
        const data = event.split(/\r?\n/).filter(line => line.startsWith("data:"))
          .map(line => line.slice(5).trimStart()).join("\n").trim();
        if (!data) continue;
        if (data === "[DONE]") return;
        const result = JSON.parse(data);
        if (result.error || result.detail) throw Error(result.error?.message || result.detail || String(result.error));
        const content = result.choices?.[0]?.delta?.content;
        if (typeof content === "string" && content.length) onText(content);
      }
      if (done) throw Error("Stream ended before the completion marker.");
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { clock, pageGrid, percent, interval, series, scaleMax, readChat };
}
if (typeof window !== "undefined") dashboard();

function dashboard() {
  const $ = id => document.getElementById(id);
  const text = (id, value) => {
    if ($(id).textContent !== String(value)) $(id).textContent = value;
  };
  const tag = (name, value, className) => {
    const el = document.createElement(name);
    if (value != null) el.textContent = value;
    if (className) el.className = className;
    return el;
  };
  function svg(parent, name, attrs, content) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [attr, value] of Object.entries(attrs)) el.setAttribute(attr, value);
    if (content != null) el.textContent = content;
    parent.append(el);
    return el;
  }

  const replay = Array.isArray(window.TORCH_REPLAY);
  const frames = replay ? window.TORCH_REPLAY : [];
  let state, connected = false, pending = false, controller, toastTimer;
  let windowS = 60, zoom = 1, typeFilter = "", filter = "all";
  let currentRequest = null, cursor = null, pageIndex = null;
  const rows = new Map();
  const chart = $("chart"), grid = $("map"), scroller = $("mapScroll");
  const writable = () => !replay && connected && !pending;

  function toast(message, error = false) {
    text("notice", message);
    $("notice").classList.toggle("error", error);
    $("notice").hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => $("notice").hidden = true, error ? 8000 : 3500);
  }

  function connection(ok, reason = "") {
    connected = ok;
    $("status").dataset.mode = !ok ? "offline" : replay ? "replay" : "online";
    text("status", !ok ? "Offline" : replay ? "Trace replay" : "Live");
    $("offline").hidden = ok;
    text("offline", ok ? "" : (state ? "Showing the last received sample. " : "") + reason);
    enableControls();
  }

  function enableControls() {
    for (const id of ["policy","clearCache","launch","run","generate"]) $(id).disabled = !writable();
    for (const row of rows.values()) row.cancel.disabled = !writable();
    const locked = !writable() || !state?.runtime || state.stats.active > 0 || state.stats.queued > 0;
    for (const id of ["tuneRuntime","packing","lookahead","reservation"]) $(id).disabled = locked;
  }

  function showTip(el, frame, left, top, value) {
    el.textContent = value;
    el.hidden = false;
    const x = left + 14 + el.offsetWidth > frame.clientWidth ? left - 14 - el.offsetWidth : left + 14;
    el.style.left = Math.max(0, x) + "px";
    el.style.top = clamp(top - 26, 0, Math.max(0, frame.clientHeight - el.offsetHeight)) + "px";
  }

  let highlights, marker, scale;
  function performancePanel() {
    const width = $("plot").clientWidth, height = $("plot").clientHeight;
    if (!state || !width || !height) return;
    chart.replaceChildren();
    const end = state.time;
    const points = (state.history || []).filter(p => finite(p.time) && p.time >= end - windowS && p.time <= end);
    const hasRate = points.some(p => finite(p.tokens_s));
    const hasLatency = points.some(p => finite(p.ttft_p95_ms));
    const ready = hasRate || hasLatency;
    $("chartMessage").hidden = ready;
    $("chartTip").hidden = true;
    scale = null;
    if (!ready) return;
    const start = Math.min(points[0].time, end - 1);
    const maxRate = scaleMax(points.map(p => p.tokens_s));
    const maxLatency = scaleMax(points.map(p => p.ttft_p95_ms));
    const left = hasRate ? 37 : 4, right = width - (hasLatency ? 41 : 5), top = 10, bottom = height - 25;
    const x = t => left + (t - start) / (end - start) * (right - left);
    const y = max => n => bottom - (n / max) * (bottom - top);
    scale = {points, x, start, end, left, right, top, bottom, rateY:y(maxRate), latencyY:y(maxLatency)};
    const defs = svg(chart, "defs", {});
    const grad = svg(defs, "linearGradient", {id:"area", x1:0, y1:0, x2:0, y2:1});
    svg(grad, "stop", {offset:0, "stop-color":"#ff8245","stop-opacity":.24});
    svg(grad, "stop", {offset:1, "stop-color":"#ff8245","stop-opacity":.015});
    const tickLabel = n => n >= 1000 ? Number((n/1000).toFixed(1)) + "k" : Number(n.toFixed(n < 5 ? 2 : 1));
    for (let i = 0; i <= 4; i++) {
      const tick = bottom - (bottom - top) * i / 4;
      svg(chart, "line", {x1:left, y1:tick, x2:right, y2:tick, stroke:"#34383c", "stroke-dasharray":i ? "3 4" : "none"});
      if (hasRate) svg(chart, "text", {x:left - 8, y:tick + 4, class:"axisLeft", "text-anchor":"end"}, tickLabel(maxRate * i / 4));
      if (hasLatency) svg(chart, "text", {x:right + 8, y:tick + 4, class:"axisRight"}, tickLabel(maxLatency * i / 4));
    }
    const ticks = clamp(Math.floor((right-left)/78), 2, 6);
    for (let i = 0; i <= ticks; i++) {
      const sec = (end - start) * (1 - i / ticks);
      const label = sec ? "−" + format(sec, end-start < 8 ? 1 : 0) + "s" : replay ? "0s" : "now";
      svg(chart, "text", {x:x(end-sec), y:height-4, "text-anchor":!i ? "start" : i === ticks ? "end" : "middle"}, label);
    }
    highlights = svg(chart,"g",{});
    for (const [key, getY, color] of [["tokens_s",scale.rateY,"#ff8245"],["ttft_p95_ms",scale.latencyY,"#56d4c0"]]) {
      const {line, area} = series(points,key,x,getY);
      if (!line) continue;
      if (key === "tokens_s") svg(chart,"path",{d:area,fill:"url(#area)"});
      svg(chart,"path",{d:line,stroke:color,"stroke-width":2,"stroke-linejoin":"round","stroke-linecap":"round",fill:"none"});
      for (let i=0; i<points.length-1; i++) {
        if (finite(points[i][key]) && !finite(points[i-1]?.[key]) && !finite(points[i+1][key]))
          svg(chart,"circle",{cx:x(points[i].time),cy:getY(points[i][key]),r:2.5,fill:color});
      }
      const last = points.at(-1);
      if (finite(last[key])) svg(chart,"circle",{cx:x(last.time),cy:getY(last[key]),r:3.5,fill:color,stroke:"#15181b","stroke-width":1.5});
    }
    marker = svg(chart,"g",{});
    linkRequest();
    inspectChart();
  }

  function linkRequest() {
    if (!scale) return;
    highlights.replaceChildren();
    const request = rows.get(currentRequest)?.data;
    if (!request) return;
    const span = interval(request, state.time);
    if (!span || span[1] < scale.start || span[0] > scale.end) return;
    const {x, start, end, top, bottom} = scale;
    const a = x(Math.max(start,span[0])), b = x(Math.min(end,span[1]));
    svg(highlights,"rect",{x:a,y:top,width:Math.max(1,b-a),height:bottom-top,fill:"#ffffff","fill-opacity":.075});
    const first = finite(request.ttft_ms) ? span[0] + request.ttft_ms/1000 : null;
    if (first !== null && first >= start && first <= end)
      svg(highlights,"line",{x1:x(first),x2:x(first),y1:top,y2:bottom,stroke:"#56d4c0","stroke-dasharray":"4 3"});
  }

  function inspectChart() {
    if (scale) marker.replaceChildren();
    if (!cursor || !scale) {
      $("chartTip").hidden = true;
      for (const row of rows.values()) row.element.classList.remove("linked");
      return;
    }
    const {x,left,right,points,top,bottom,rateY,latencyY} = scale;
    const px = clamp(cursor.x,left,right);
    const sample = points.reduce((a,b) => Math.abs(x(a.time)-px) < Math.abs(x(b.time)-px) ? a : b);
    const at = x(sample.time);
    svg(marker,"line",{x1:at,x2:at,y1:top,y2:bottom,stroke:"#939a9f","stroke-dasharray":"3 2"});
    for (const [value,y,color] of [[sample.tokens_s,rateY,"#ff8245"],[sample.ttft_p95_ms,latencyY,"#56d4c0"]]) {
      if (finite(value)) svg(marker,"circle",{cx:at,cy:y(value),r:4,fill:color,stroke:"#111315","stroke-width":2});
    }
    const detail = [
      "−" + format(state.time-sample.time,2) + " s",
      unit(sample.tokens_s," tok/s",1) + "  ·  " + ms(sample.ttft_p95_ms) + " p95",
      format(sample.active) + " active  ·  " + format(sample.queued) + " queued",
      format(sample.busy) + " pages held"
    ];
    showTip($("chartTip"),$("plot"),at,cursor.y,detail.join("\n"));
    for (const row of rows.values()) {
      const span = interval(row.data,state.time);
      row.element.classList.toggle("linked", !!span && span[0] <= sample.time && sample.time <= span[1]);
    }
  }
  chart.onpointermove = e => {
    const bounds = chart.getBoundingClientRect();
    cursor = {x:e.clientX-bounds.left,y:e.clientY-bounds.top};
    inspectChart();
  };
  chart.onpointerleave = () => { cursor = null; inspectChart(); };

  const legend = new Map();
  let layout, previousMap = "", selectedCell;
  for (const [key,[label,color]] of Object.entries(pageTypes)) {
    const button = tag("button"), dot = tag("b"), total = tag("span");
    dot.style.setProperty("--swatch",color);
    button.append(dot,label,total);
    button.title = "Highlight " + label.toLowerCase() + " pages";
    button.onclick = () => { typeFilter = typeFilter === key ? "" : key; pageMap(); };
    $("legend").append(button);
    legend.set(key,{button,total});
  }

  function pageMap() {
    if (!state || !scroller.clientWidth) return;
    const pages = state.pages || [];
    const counts = new Map();
    for (const p of pages) counts.set(pageType(p), (counts.get(pageType(p)) || 0) + 1);
    const free = counts.get("free") || 0;
    text("used", pages.length && !counts.has("unknown") ? format(pages.length-free) : "—");
    text("capacity", pages.length ? "/ " + format(pages.length) : "");
    $("mapMessage").hidden = !!pages.length;
    $("zoomIn").disabled = !pages.length || zoom >= 8;
    $("zoomOut").disabled = zoom === 1;
    text("zoom",zoom + "×");
    for (const [key,{button,total}] of legend) {
      button.hidden = !counts.has(key) && !["shared","cached","free",counts.has("active") ? "active" : "private"].includes(key);
      button.setAttribute("aria-pressed",typeFilter === key);
      total.textContent = format(counts.get(key) || 0);
    }
    if (legend.get(typeFilter)?.button.hidden) typeFilter = "";
    const width = scroller.clientWidth, height = scroller.clientHeight;
    const signature = [width,height,zoom,pages.length].join("/");
    if (signature !== previousMap) {
      previousMap = signature;
      grid.replaceChildren();
      selectedCell = null;
      pageIndex = null;
      $("mapTip").hidden = true;
      if (!pages.length) { layout = null; grid.setAttribute("height",0); return; }
      layout = pageGrid(pages.length,width,height,zoom);
      const {cols,rows,w,h} = layout;
      const gap = clamp(Math.min(w,h)*.18, .8, 4);
      grid.setAttribute("height",Math.floor(h*rows));
      for (let i=0; i<pages.length; i++) {
        svg(grid,"rect",{x:(i%cols)*w+gap/2,y:Math.floor(i/cols)*h+gap/2,
          width:Math.max(.5,w-gap),height:Math.max(.5,h-gap),rx:Math.min(2.5,gap/1.45)});
      }
    }
    for (let i=0; i<pages.length; i++) {
      const key = pageType(pages[i]), cell = grid.children[i];
      const opacity = typeFilter && key !== typeFilter ? ".18" : "1";
      if (cell.getAttribute("fill") !== pageTypes[key][1]) cell.setAttribute("fill",pageTypes[key][1]);
      if (cell.getAttribute("opacity") !== opacity) cell.setAttribute("opacity",opacity);
    }
    inspectPage(pageIndex);
  }

  function inspectPage(index, keyboard = false) {
    selectedCell?.classList.remove("selected");
    pageIndex = index;
    selectedCell = index === null ? null : grid.children[index];
    if (!layout || !selectedCell) { $("mapTip").hidden = true; return; }
    selectedCell.classList.add("selected");
    const {cols,w,h} = layout;
    const left = (index%cols+.5)*w, top = Math.floor(index/cols)*h;
    if (keyboard && (top < scroller.scrollTop || top+h > scroller.scrollTop+scroller.clientHeight))
      scroller.scrollTop = top;
    const type = pageTypes[pageType(state.pages[index])][0];
    const size = state.page_size;
    const description = {
      free:"Unallocated", cached:"Idle cached prefix",
      private:"One owner · unindexed", active:"One owner · indexed",
      shared:"Multiple owners"
    }[pageType(state.pages[index])];
    const pageSize = (description ? "\n" + description : "") +
      (finite(size) ? "\n" + format(size) + " tokens/page" : "");
    showTip($("mapTip"),$("mapFrame"),left,top + h/2 - scroller.scrollTop,
      "Page " + index + "  ·  " + type + pageSize);
  }
  scroller.onpointermove = e => {
    if (!layout) return;
    const bounds = grid.getBoundingClientRect();
    const {w,h,cols} = layout;
    const column = Math.floor((e.clientX-bounds.left)/w);
    const index = Math.floor((e.clientY-bounds.top)/h)*cols + column;
    inspectPage(index >= state.pages.length || column >= cols ? null : index);
  };
  scroller.onpointerleave = scroller.onblur = () => inspectPage(null);
  scroller.onscroll = () => { if (!scroller.matches(":focus-visible")) inspectPage(null); };
  scroller.onkeydown = e => {
    if (!layout) return;
    const step = {ArrowLeft:-1,ArrowRight:1,ArrowDown:layout.cols,ArrowUp:-layout.cols}[e.key];
    if (!step) return;
    e.preventDefault();
    inspectPage(pageIndex === null ? 0 : clamp(pageIndex + step,0,state.pages.length-1),true);
  };
  function changeZoom(next) {
    zoom = next;
    scroller.scrollTop = 0;
    pageMap();
    requestAnimationFrame(pageMap);
  }
  $("zoomOut").onclick = () => changeZoom(zoom/2);
  $("zoomIn").onclick = () => changeZoom(zoom*2);
  $("zoom").onclick = () => changeZoom(1);

  function requestRow(id) {
    const element = tag("tr");
    element.tabIndex = 0;
    const cells = Array.from({length:9}, () => element.appendChild(tag("td")));
    const status = tag("span",null,"state");
    const progress = tag("span",null,"progress"), output = tag("span");
    const cancel = tag("button",null,"icon");
    const icon = svg(cancel,"svg",{"aria-hidden":true});
    svg(icon,"use",{href:"#close"});
    cancel.title = "Cancel request " + id;
    cancel.setAttribute("aria-label",cancel.title);
    cancel.onclick = () => confirmAction("Cancel request?", "Stop generation for " + id + "?", "Cancel request",
      () => post("cancel",{id},"Cancellation requested."));
    cells[0].textContent = cells[0].title = id;
    cells[2].append(status);
    cells[5].append(progress,output);
    cells[8].append(cancel);
    element.onpointerenter = element.onfocusin = () => { currentRequest = id; linkRequest(); };
    element.onpointerleave = element.onfocusout = () => { currentRequest = null; linkRequest(); };
    return {element,cells,status,progress,output,cancel};
  }

  function requests() {
    const body = $("requests"), items = state.requests || [];
    const shown = items.filter(r => filter === "all" || liveStates.has(r.state) === (filter === "running"));
    const visible = new Set(shown.map(r => r.id));
    for (const [id,row] of rows) if (!visible.has(id)) {
      row.element.remove();
      rows.delete(id);
      if (currentRequest === id) currentRequest = null;
    }
    shown.forEach((r,i) => {
      if (!rows.has(r.id)) rows.set(r.id, requestRow(r.id));
      const row = rows.get(r.id);
      const {element,cells,status,progress,output,cancel} = row;
      row.data = r;
      if (body.children[i] !== element) body.insertBefore(element,body.children[i] || null);
      cells[1].title = cells[1].textContent = r.tenant ?? "—";
      status.textContent = status.dataset.state = r.state;
      cells[3].textContent = format(r.prompt);
      cells[4].textContent = format(r.reused);
      progress.style.setProperty("--bar",liveStates.has(r.state) ? "var(--hot)" : "#677583");
      progress.style.setProperty("--fill",clamp(percent(r.generated,r.limit) ?? 0,0,100)+"%");
      output.textContent = format(r.generated) + " / " + format(r.limit);
      cells[6].textContent = ms(r.ttft_ms);
      cells[7].textContent = unit(r.age_s," s",2);
      cancel.hidden = replay || !liveStates.has(r.state);
      cancel.disabled = !writable();
    });
    $("noRequests").hidden = !!shown.length;
    text("noRequests",items.length ? "No requests match this filter." : replay ? "No requests in this frame." : "Run a workload or send a prompt in Playground to inspect requests.");
    linkRequest();
    inspectChart();
  }

  function segment(id, handler) {
    const buttons = [...$(id).children];
    for (const button of buttons) button.onclick = () => {
      for (const b of buttons) b.setAttribute("aria-pressed",b === button);
      handler(button.dataset);
    };
  }
  segment("windows",data => { windowS = Number(data.seconds); performancePanel(); });
  segment("filters",data => { filter = data.filter; if (state) requests(); });

  const reasons = {
    latency:["Latency","The adaptive score favored this request while fewer than half the pages were held."],
    pressure:["Pressure","The adaptive score favored this request with at least half the pages held."],
    age:["Age guard","The oldest request reached the age or bypass limit and took priority."],
    prefix:["Prefix","This request could reuse the most prompt tokens among candidates that fit."],
    fifo:["FIFO","The oldest request fit the current page budget."],
    drain:["Draining","The oldest request reached the wait limit. Existing work must release pages before it can run."],
    capacity:["Capacity","No candidate in the scheduling window fit the remaining page budget."]
  };
  function scheduler() {
    const controller = state.controller;
    $("decisionTab").hidden = !controller;
    if (!controller) {
      if (!$("decisions").hidden) tab("monitor");
      return;
    }
    if ($("decisions").hidden) return;
    const d = controller.last;
    const reason = d?.reason;
    text("reason",reasons[reason]?.[0] || "—");
    text("decisionKey",d?.key || (d ? "Admission deferred" : "Waiting for work"));
    text("why",reasons[reason]?.[1] || "The scheduler will report a decision when requests enter the queue.");
    const pressure = finite(d?.pressure) ? d.pressure * 100 : null;
    text("pressure",unit(pressure,"%",1));
    $("pressureTrack").firstElementChild.style.width = clamp(pressure ?? 0,0,100)+"%";
    text("extra",d?.key ? format(d.extra) : "—");
    text("decisionReuse",d?.key ? format(d.reused) : "—");
    text("score",["pressure","latency"].includes(reason) ? ms(d.score_ms) : "—");
    const admissions = Object.entries(controller.admissions || {}).filter(([,n]) => finite(n));
    const total = admissions.reduce((n,[,v]) => n+v,0);
    text("admitted",format(total) + " total");
    text("bypasses",format(controller.bypasses));
    text("waiting",format(state.stats.queued));
    text("rejected",format(state.stats.rejected));
    const report = $("reasons");
    report.replaceChildren();
    for (const key of ["latency","pressure","age","prefix","fifo"]) {
      const count = controller.admissions?.[key] ?? 0;
      const line = tag("div",null,"admission");
      const bar = tag("div"), fill = tag("div");
      fill.style.width = (percent(count,total) ?? 0)+"%";
      bar.append(fill);
      line.append(tag("span",reasons[key][0]),bar,tag("strong",format(count)));
      report.append(line);
    }
    text("prefillCost",unit(controller.prefill_ms_per_token," ms",3));
    text("decodeCost",unit(controller.decode_ms," ms",2));
    text("pageCost",unit(controller.page_cost_ms," ms",2));
  }

  let applied = "";
  function runtimeInfo(snap) {
    const r = snap.runtime, archive = snap.archive, s = snap.stats;
    $("runtimePanel").hidden = !r || replay;
    $("tierPanel").hidden = !r;
    if (!r) return;
    const reserve=snap.reservation;
    $("reservationPanel").hidden=!reserve || replay;
    if (reserve) {
      const elastic=reserve.mode!=="full";
      text("reservationMode",reserve.mode==="adaptive" ? "Estimate by tenant" : elastic ? "Grow as needed" : "Full output limit");
      text("reserveActive",format(reserve.peak_active));
      text("reserveDeferred",format(reserve.peak_unreserved_pages));
      text("reserveAdded",format(reserve.growth_pages));
      text("reserveSpare",elastic ? format(reserve.minimum_slack) : "—");
      text("reserveHeld",format(reserve.holds));
      text("reserveWait",format(reserve.growth_waits));
      text("reservationHelp",reserve.mode==="adaptive" ?
        "Each tenant starts with full reservations. After two completed answers, the engine uses recent lengths to estimate space. It made "+format(reserve.predicted_short)+" smaller reservations and "+format(reserve.predicted_full)+" full reservations. Every request keeps its original limit." : elastic ?
        "The allocator adds pages as answers grow. A younger request can wait at a page boundary to keep an older one moving. Spare pages are measured after protecting completion in admission order." :
        "Each request reserves space for its entire output limit up front. For short answers with large limits, try Grow as needed in Execution settings. Counters cover the whole session.");
    }
    const key = [snap.max_active,r.lookahead,r.packing,reserve?.mode].join("/");
    if (key !== applied) {
      const choices = $("lookahead");
      choices.replaceChildren(new Option("Off","0"));
      for (let count=1; count<=Math.min(16,snap.max_active-1); count++) {
        choices.add(new Option(count + (count===1 ? " token" : " tokens"),String(count)));
      }
      choices.value = String(r.lookahead);
      $("packing").value = r.packing ? "on":"off";
      $("reservation").value = reserve?.mode || "full";
      applied = key;
    }
    text("tuningStatus",s.active+s.queued ? "Available when idle":"Ready");
    text("outputHead",({fp16:"FP16",int4:"INT4",refine:"INT4 + FP16",gather:"Row gather",bounded:"INT8 bounds + FP16",windowed:"Windowed INT4"})[r.head] || "—");
    text("precision",String(r.prompt_math || "—").replace("_"," / ").toUpperCase());
    text("graphReplays",format(r.graph_replays));
    text("packedPrompts",format(s.packed_prompts));
    text("verifiedDrafts",format(s.accepted) + " / " + format(s.proposed));
    text("retryCount",format(r.precision_retries));
    text("attentionMode",r.prompt_math==="stable"?"Paged · fixed":r.prompt_attention==="tiled"?"CUDA tiles":"SDPA");
    text("tiledLayers",format(r.tiled_attention_calls));
    text("vocabSource",r.vocab_source==="checkpoint"?"File map":r.vocab_source==="pinned"?"Pinned copy":
      r.head==="gather"?"Row gather":r.head==="windowed"?"File + staging":"GPU");
    text("gpuPayload",unit(r.gpu_weights_mib/1024," GiB",2));
    text("pinnedHead",unit(r.pinned_head_mib," MiB",1));
    text("peakSharing",format(snap.page_peaks?.saved));
    text("archiveMode",archive ? archive.policy + " · " + unit(archive.bytes/1048576," MiB"):"Host cache off");
    text("archivePages",archive ? format(archive.cached_pages) + " / " + format(archive.data_pages):"—");
    text("restoredTokens",archive ? format(archive.recall_tokens):"—");
    text("transferTime",archive ? ms((archive.save_ms || 0)+(archive.recall_ms || 0)):"—");
    text("tierHelp",archive ?
      "The host cache stores complete pages and scales. Transfer time counts the synchronized save and restore calls since startup." :
      "To keep evicted prefixes in a bounded RAM cache, launch with --host-mib 128. Pinned output weights are separate from cached tokens.");
    const stream=snap.layer_stream;
    if (stream) {
      text("tierHelp","Projection streaming is active for "+format(stream.file_layers)+
        " layers. Host-to-device traffic so far is "+unit(stream.h2d_projection_bytes/1073741824," GiB",2)+
        ". Device staging occupies "+unit(stream.device_staging_bytes/1048576," MiB",1)+
        ". Model transfers are separate from KV transfers.");
    }
    const windows=snap.vocabulary_windows;
    if (windows) {
      const lead=stream ? $("tierHelp").textContent+" " : "All body projections remain on the GPU. ";
      text("tierHelp", lead+"The vocabulary moves through "+format(windows.windows)+
        " row windows. Device staging uses "+unit(windows.device_bytes/1048576," MiB",1)+
        ". Uploaded "+unit(windows.uploaded/1073741824," GiB",2)+" of vocabulary weights since startup.");
    }
  }

  function render(snapshot) {
    if (!snapshot || !snapshot.stats || !finite(snapshot.time)) throw Error("No usable engine snapshot.");
    state = snapshot;
    const s = snapshot.stats, g = snapshot.gpu || {};
    if (snapshot.healthy === false) {
      connection(false,replay ? "The engine was unavailable at this point in the trace." : "The GPU worker has stopped.");
      if (replay) text("status","Trace replay");
    } else connection(true);
    text("uptime",clock(snapshot.uptime_s,true));
    text("model",snapshot.model || "Inference monitor");
    text("device",snapshot.device || "Device unavailable");
    text("dtype",snapshot.kv_dtype ? String(snapshot.kv_layout||snapshot.kv_dtype).toUpperCase() + " KV" : "KV format unavailable");
    text("context",unit(snapshot.max_context," context") + " · " + unit(snapshot.max_active," slots"));
    if (!pending && document.activeElement !== $("policy")) $("policy").value = snapshot.policy;
    text("tracePolicy",({fifo:"FIFO",prefix:"Prefix",adaptive:"Adaptive"}[snapshot.policy] || "Unknown") + " scheduler");
    text("throughput",format(s.tokens_s,1));
    text("latency",format(s.ttft_p95_ms,s.ttft_p95_ms < 100 ? 1 : 0));
    text("ttft",ms(s.ttft_p50_ms));
    text("tpot",ms(s.tpot_p50_ms));
    text("generated",format(s.generated));
    text("reuse",format(percent(s.reused,s.prompt),1));
    $("reuse").title = format(s.reused) + " reused of " + format(s.prompt) + " prompt tokens";
    text("size",unit(snapshot.page_size," tokens/page"));
    text("kv",unit(g.kv_mib," MiB",g.kv_mib < 10 ? 1 : 0));
    text("evictions",format(s.evictions));
    const deviceMemory = finite(g.used_mib) && finite(g.total_mib);
    const torchMemory = !deviceMemory && finite(g.allocated_mib) && finite(g.reserved_mib);
    const used = torchMemory ? g.allocated_mib : g.used_mib;
    const total = torchMemory ? g.reserved_mib : g.total_mib;
    text("memoryLabel",torchMemory ? "Torch allocated / reserved" : "GPU memory");
    $("memoryLabel").title = torchMemory ? "This process only" : "Device totals include other processes";
    text("vram",deviceMemory || torchMemory ? format(used/1024,1) + " / " + format(total/1024,1) + " GiB" : "—");
    text("util",unit(g.util_pct,"%"));
    text("temp",unit(g.temp_c," °C"));
    text("power",unit(g.power_w," W",1));
    $("memoryBar").style.setProperty("--fill",clamp(percent(used,total) ?? 0,0,100)+"%");
    $("computeBar").style.setProperty("--fill",clamp(g.util_pct ?? 0,0,100)+"%");
    $("counts").replaceChildren();
    for (const key of ["active","queued","completed","cancelled","failed"]) {
      const item = tag("span");
      item.append(tag("strong",format(s[key])),key);
      if (key === "failed" && s[key]) item.className = "error";
      $("counts").append(item);
    }
    if (snapshot.max_output > 0) {
      for (const id of ["limit","maxTokens"]) {
        const field = $(id), max = id === "limit" ? Math.min(snapshot.max_output,128) : snapshot.max_output;
        if (!field.max || +field.max !== max) {
          field.max = max;
          if (+field.value > max) field.value = max;
        }
      }
    }
    runtimeInfo(snapshot);
    scheduler();
    requests();
    performancePanel();
    pageMap();
  }

  new ResizeObserver(() => { performancePanel(); pageMap(); }).observe($("plot"));
  new ResizeObserver(pageMap).observe(scroller);
  const tabs = {monitor:"monitorTab",decisions:"decisionTab",lab:"labTab"};
  function tab(view) {
    for (const [name,id] of Object.entries(tabs)) {
      $(id).setAttribute("aria-pressed",view === name);
      $(name).hidden = view !== name;
    }
    if (view === "lab") $("prompt").focus();
    if (view === "decisions") scheduler();
    if (view === "monitor") { performancePanel(); pageMap(); }
  }
  for (const [name,id] of Object.entries(tabs)) $(id).onclick = () => tab(name);

  async function fetchChecked(url, options = {}) {
    const response = await fetch(url,{cache:"no-store",...options});
    if (!response.ok) {
      const data = await response.json().catch(() => null);
      throw Error(data?.detail || data?.error?.message || "HTTP " + response.status);
    }
    return response;
  }

  function send(url, data, signal) {
    return fetchChecked(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data),signal});
  }

  let pollTimer, pollVersion = 0;
  async function poll() {
    if (replay) return;
    const version = ++pollVersion;
    clearTimeout(pollTimer);
    try {
      const response = await fetchChecked("api/state",{signal:AbortSignal.timeout(6000)});
      const data = await response.json();
      if (version === pollVersion) render(data);
    } catch (error) {
      if (version === pollVersion) connection(false,"Cannot refresh engine state. " + error.message + " Retrying…");
    } finally {
      if (version === pollVersion) pollTimer = setTimeout(poll,document.hidden ? 2500 : connected ? 600 : 2000);
    }
  }
  async function post(action, body, message) {
    if (!writable()) return;
    pending = true;
    enableControls();
    try {
      await send("api/" + action,body,AbortSignal.timeout(30000));
      toast(message);
    } catch (error) {
      toast(error.message,true);
      if (action === "policy") $("policy").value = state.policy;
    } finally {
      pending = false;
      enableControls();
      poll();
    }
  }

  function confirmAction(title,body,label,action) {
    if (!writable()) return;
    const dialog = $("confirm");
    text("confirmTitle",title);
    text("confirmText",body);
    text("confirmAction",label);
    dialog.returnValue = "";
    dialog.onclose = () => { if (dialog.returnValue === "confirm") action(); };
    dialog.showModal();
  }
  $("policy").onchange = e => {
    const policy = e.target.value;
    e.target.blur();
    post("policy",{policy},"Scheduler updated.");
  };
  $("tuneRuntime").onclick = () => {
    if (!writable() || !state?.runtime) return;
    const packing=$("packing").value==="on", lookahead=Number($("lookahead").value);
    const reservation=$("reservation").value;
    const apply=()=>{applied="";post("tuning",{packing,lookahead,reservation},"Settings applied.");};
    if (packing!==state.runtime.packing) {
      confirmAction("Change prompt packing?","This will clear the idle GPU and host prefix caches. Request history stays available.","Apply and clear",apply);
    } else apply();
  };
  $("clearCache").onclick = () => confirmAction("Clear prefix cache?",
    "Remove cached prefixes from this engine. Later requests may need to recompute prompt tokens.",
    "Clear cache",() => post("clear",{},"Cache clear requested."));
  $("launch").onclick = () => $("workload").showModal();
  for (const button of document.querySelectorAll(".dismiss")) button.onclick = () => $("workload").close();
  $("job").onsubmit = event => {
    event.preventDefault();
    if (!writable()) return;
    $("workload").close();
    tab("monitor");
    post("workload",{pattern:$("pattern").value,count:Number($("count").value),max_tokens:Number($("limit").value)},"Workload submitted.");
  };

  $("chat").onsubmit = async event => {
    event.preventDefault();
    if (!writable() || controller) return;
    const content = $("prompt").value;
    if (!content.trim()) { $("prompt").focus(); toast("Enter a prompt first.",true); return; }
    controller = new AbortController();
    $("generate").hidden = true;
    $("stop").hidden = false;
    $("copy").disabled = true;
    $("chatStatus").classList.remove("error");
    text("response","");
    text("chatStatus","Waiting for the first token…");
    const started = performance.now();
    let first;
    try {
      const response = await send("v1/chat/completions",{
        model:state.model,messages:[{role:"user",content}],temperature:0,
        max_tokens:Number($("maxTokens").value),stream:true
      },controller.signal);
      await readChat(response.body, chunk => {
        if (first == null) {
          first = performance.now() - started;
          text("chatStatus","Streaming · First text received in " + ms(first));
        }
        $("response").append(chunk);
      });
      text("chatStatus",first == null ? "Stream finished without text." :
        "First text in " + ms(first) + " · " + unit((performance.now()-started)/1000," s",2) + " total · Client timing");
    } catch (error) {
      const aborted = controller.signal.aborted;
      $("chatStatus").classList.toggle("error",!aborted);
      text("chatStatus",aborted ? "Stream stopped." : error.message);
    } finally {
      controller = null;
      $("generate").hidden = false;
      $("stop").hidden = true;
      $("copy").disabled = !$("response").textContent;
      poll();
    }
  };
  $("stop").onclick = () => controller?.abort();
  $("copy").onclick = async () => {
    try { await navigator.clipboard.writeText($("response").textContent); toast("Response copied."); }
    catch { toast("Clipboard access unavailable. Select the output to copy it.",true); }
  };

  function replayControls() {
    $("controls").hidden = $("labTab").hidden = $("clearCache").hidden = true;
    $("transport").hidden = false;
    if (!frames.length) {
      $("transport").hidden = true;
      connection(false,"This trace contains no snapshots.");
      return;
    }
    const last = frames.length-1;
    const play = $("toggleReplay"), seek = $("seek"), speed = $("speed");
    let index = Number.isInteger(window.TORCH_FRAME) ? clamp(window.TORCH_FRAME,0,last) : last;
    let timer, playing = false;
    play.disabled = seek.disabled = speed.disabled = !last;
    seek.max = last;
    function playbackButton() {
      play.querySelector("use").setAttribute("href",playing ? "#pause" : index === last ? "#restart" : "#play");
      play.title = playing ? "Pause trace" : index === last ? "Restart trace" : "Play trace";
      play.setAttribute("aria-label",play.title);
    }
    function display() {
      clearTimeout(timer);
      if (index === last) playing = false;
      seek.value = index;
      const elapsed = frames[index].time - frames[0].time;
      text("elapsed",clock(elapsed) + " / " + clock(frames[last].time-frames[0].time));
      seek.title = "Frame " + (index+1) + " of " + frames.length;
      seek.setAttribute("aria-valuetext",seek.title);
      playbackButton();
      try { render(frames[index]); }
      catch (error) { connection(false,error.message); }
      if (playing) {
        const delay = (frames[index+1].time-frames[index].time)*1000 / Number(speed.value);
        timer = setTimeout(() => { index++; display(); },Math.max(16,delay));
      }
    }
    play.onclick = () => {
      playing = !playing;
      if (playing && index === last) index = 0;
      display();
    };
    seek.oninput = () => { playing = false; index = Number(seek.value); display(); };
    speed.onchange = display;
    display();
  }
  if (replay) replayControls();
  else {
    document.addEventListener("visibilitychange",() => { if (!document.hidden) poll(); });
    poll();
  }
}
