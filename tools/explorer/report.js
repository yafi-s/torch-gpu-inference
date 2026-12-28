"use strict";

const data = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const esc = value => String(value).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const fmt = (n,k=2) => n.toLocaleString("en-US",{minimumFractionDigits:k,maximumFractionDigits:k});
const int = n => fmt(n,0);
const signed = (n,k=1) => (n>0?"+":n<0?"−":"") + fmt(Math.abs(n),k)+"%";
const median = values => {
  const sorted = [...values].sort((a,b)=>a-b);
  return (sorted[Math.floor((sorted.length-1)/2)] + sorted[Math.floor(sorted.length/2)])/2;
};
const sum = (rows,key) => rows.reduce((n,row)=>n+row[key],0);
const table = (heads,rows) =>
  "<thead><tr>"+heads.map(h=>`<th>${h}</th>`).join("")+"</tr></thead><tbody>"+
  rows.map(r=>`<tr>${r.map(cell=>`<td>${cell}</td>`).join("")}</tr>`).join("")+"</tbody>";
const scroll = (heads,rows,cls="") => `<div class="scroll"><table class="${cls}">${table(heads,rows)}</table></div>`;
let size="7b", view="direct", shape=4, metric="rate", profile="torch", run=0, phase="prefill", tokenIndex=0;
const latest = () => data[size].wave ? "wave" : data[size].matched ? "matched" : "original";
let stack=latest(), reference="vllm";
const model = () => data[size][stack];
const cell = () => model().cells[shape];
const pairedSummary = c => reference==="control" ? c.vsControl[profile] : c.summary[profile];
const refLabel = () => reference==="control" ? "Control" : "vLLM";
const names = () => ({vllm:"vLLM Windows",control:"Torch control",bounded:"Torch bounded",torch:size==="7b"?"Torch speed":"Torch FP16"});
const isRate = () => metric==="rate";
const label = c => `${c.batch} × ${int(c.length)}`;
const score = row => isRate()?row.out_tps:row.median_first_ms;
const units = () => isRate()?"tok/s":"ms";
function pressed(buttons,key,value) {
  for (const b of buttons) b.setAttribute("aria-pressed",b.dataset[key]===String(value));
}
function group(id,key,callback) {
  const buttons = $(id).querySelectorAll("button");
  for (const b of buttons) b.onclick = () => {
    pressed(buttons,key,b.dataset[key]);
    callback(b.dataset[key]);
  };
}
function render() {
  const primary = view==="direct";
  $("direct").hidden = !primary;
  $("answers").hidden = view!=="answers";
  $("traffic").hidden = view!=="traffic";
  $("other").hidden = primary || view==="answers" || view==="traffic";
  $("download").hidden = !primary;
  for (const b of document.querySelectorAll("nav button"))
    b.hidden = size==="small" && !["direct","quality"].includes(b.dataset.view);
  pressed(document.querySelectorAll("nav button"),"view",view);
  if (primary) {
    const {source,label,rounds,matched}=model();
    const wave=stack==="wave";
    $("direct").classList.toggle("wave",wave);
    $("stack").querySelector('[data-stack="wave"]').hidden=!data[size].wave;
    const bounded=$("profile").querySelector('[value="bounded"]');
    bounded.hidden=bounded.disabled=!wave;
    const compiled=$("stack").querySelector('[data-stack="matched"]');
    compiled.disabled=!data[size].matched;
    compiled.title=compiled.disabled?"No complete compiled comparison for this model.":"Matched PyTorch and CUDA versions";
    pressed($("stack").querySelectorAll("button"),"stack",stack);
    $("setupNote").textContent=wave?
      "Four rotated launches · Compiled vLLM 0.36 · Packed Torch prompts · PyTorch 2.14.1 and CUDA 13.2":matched?
      "vLLM 0.36 with TorchInductor · Torch with packed prompts · Both on PyTorch 2.14.1 and CUDA 13.2":
      "vLLM 0.36 without TorchInductor · Torch without prompt packing · Different PyTorch and CUDA versions";
    $("source").textContent = `evidence/direct/${source}.json  ·  direct-${label}-{engine}-{${rounds.join(",")}}.json` + (wave?" · wave-launches.json":"");
    chart();
    detail();
    protocol();
  } else if (view==="traffic") {
    traffic();
  } else if (view==="answers") {
    answers();
  } else {
    $("phase").hidden = view!=="quality";
    ({quality,context,lookup,http})[view]();
  }
}

function chart() {
  $("chartTitle").textContent = isRate()?"Output throughput":"Time to first token";
  $("scope").textContent = isRate()?
    "Median group rate including queue time and prefill. Each request generated 96 tokens.":
    "Median per request, from submission through the first token. Lower is better.";
  $("legend").innerHTML = model().engines.map(key=>`<span data-engine="${key}">${names()[key]}</span>`).join("");
  const perRow=$("perRow").checked;
  const max=Math.max(...model().cells.flatMap(c=>Object.values(c.summary).map(score)));
  $("scale").textContent = perRow ? units() : `0 – ${fmt(max)} ${units()}`;
  $("shapes").replaceChildren();
  model().cells.forEach((c,index)=>{
    const limit = perRow ? Math.max(...Object.values(c.summary).map(score)) : max;
    const button = document.createElement("button");
    button.className="shape";
    button.setAttribute("aria-pressed",shape===index);
    button.setAttribute("aria-label",`${c.batch} requests, ${c.length} prompt tokens. `+
      model().engines.map(k=>names()[k]+" "+fmt(score(c.summary[k]))+" "+units()).join(", "));
    button.innerHTML=`<span class="key">${label(c)}<small>${int(c.batch*c.pairs.length)} requests</small></span>
      <span class="stacks">${model().engines.map(key=>{
        const value = score(c.summary[key]);
        return `<span class="line" data-engine="${key}"><i style="width:${100*value/limit}%"></i><b>${fmt(value)}</b></span>`;
      }).join("")}</span>`;
    button.onclick=()=>{
      shape=index;
      for (const other of $("shapes").children) other.setAttribute("aria-pressed",other===button);
      detail();
    };
    $("shapes").append(button);
  });
  $("scopeNote").textContent=`Choose a row to inspect all ${cell().pairs.length} paired groups. `+
    (perRow?"Each row starts at zero and scales to its own maximum.":"All rows share a zero-based scale.");
}

function detail() {
  const canCompare=stack==="wave" && profile!=="control";
  if(!canCompare) reference="vllm";
  $("referenceRow").hidden=!canCompare;
  $("reference").value=reference;
  const c=cell(), s=pairedSummary(c), baseline=c.summary[reference];
  const speed=isRate();
  const paired=c.pairs.map(p=>speed?p[profile].output_tps/p[reference].output_tps:median(p[profile].ttft_ms)/median(p[reference].ttft_ms));
  const wins=paired.filter(r=>speed?r>1:r<1).length;
  const delta=100*(median(paired)-1);
  $("profile").hidden=size==="small";
  $("profile").value=profile;
  $("workload").textContent=label(c)+(size==="small"?"  ·  Torch FP16":"");
  $("readout").innerHTML=`<strong>${fmt(score(c.summary[profile]))}</strong><small>${units()}</small>
    <p>${names()[reference]} &nbsp; ${fmt(score(baseline))} ${units()} &nbsp; · &nbsp; <b>${signed(delta)} paired</b></p>`;
  $("launches").innerHTML=`<div class="pairRow">Faster groups vs ${refLabel()} <strong>${wins} / ${paired.length}</strong></div>
    <div class="launches">${model().rounds.map((round,i)=>`<button data-index="${i}" aria-pressed="${i===run}">
      Round ${round}<span class="marks">${paired.slice(4*i,4*i+4).map(n=>
        `<i class="${n===1?"tie":(speed?n>1:n<1)?"win":""}" title="${signed(100*(n-1),2)}"></i>`).join("")}</span>
        ${signed(100*(median(paired.slice(4*i,4*i+4))-1))}</button>`).join("")}</div>
    <p>Median paired change in ${speed?"group rate":"group median latency"}. Orange marks a faster Torch group.</p>`;
  for (const b of $("launches").querySelectorAll("button")) b.onclick=()=>changeRun(+b.dataset.index);
  $("match").innerHTML=`<div class="eyebrow">Free-running agreement with ${refLabel()}</div>
    <div class="pairRow">Same first token <strong>${s.first_equal} / ${s.requests}</strong></div>
    <div class="pairRow">All 96 tokens identical <strong>${s.identical} / ${s.requests}</strong></div>`;
  const totals=model().cells.map(pairedSummary);
  const n=sum(totals,"requests");
  $("overall").innerHTML=`<span class="overline">All five workloads</span><p>${names()[profile]} had higher throughput than ${names()[reference]} in
    <strong>${sum(totals,"wins")} of ${sum(model().cells.map(c=>c.summary[profile]),"trials")} paired groups</strong>. It matched ${names()[reference]} on
    <strong>${sum(totals,"first_equal")} of ${n}</strong> first tokens and <strong>${sum(totals,"identical")} of ${n}</strong> complete outputs.</p>`;
  $("boundNote").hidden=stack!=="wave";
  if(stack==="wave") {
    const control=model().cells.map(c=>c.vsControl.bounded);
    const external=model().cells.map(c=>c.summary.bounded);
    const groups=sum(external,"trials");
    $("boundNote").innerHTML=`<h3>What the bounded head changed</h3>
      <p>With FP16 KV and FP32 prompt accumulation held fixed, bounded beat control on throughput in
      <strong>${sum(control,"wins")}/${groups}</strong> groups and reproduced <strong>${sum(control,"identical")}/${n}</strong> complete outputs.
      Against vLLM it won <strong>${sum(external,"wins")}/${groups}</strong> groups and matched <strong>${sum(external,"identical")}/${n}</strong> outputs.</p>
      <p>The greedy-only head uses INT8 error bounds to discard vocabulary rows that cannot win. It rescores every remaining candidate with the original weights.
      In a separate audit of <strong>${int(data.audit.n)} hidden vectors</strong>, screening preserved every winning ID and score from the kernel’s exhaustive scan.
      INT8 alone changed ${int(data.audit.changes)} winners. This check assumes identical inputs. Hidden states and PyTorch’s reduction order can differ.
      <a href="../docs/BOUNDED_HEAD.md">Method</a> · <a href="../evidence/bounded-7b.json">Audit records</a></p>`;
  }
  trials();
}

function changeRun(index) {
  run=index;
  pressed($("launches").querySelectorAll("button"),"index",run);
  trials();
}
const pairAt = () => cell().pairs[run*4+Number($("repeat").value)];
function matches(a,b) {
  return a.findIndex((x,i)=>x!==b[i]);
}
function trials() {
  const c=cell();
  for (const b of $("launch").querySelectorAll("button")) {
    const round=model().rounds[+b.dataset.run];
    b.hidden=round===undefined;
    if(b.hidden) continue;
    b.textContent=(b.dataset.run==="0"?"Round ":"")+round;
    b.setAttribute("aria-label","Round "+round);
  }
  pressed($("launch").querySelectorAll("button"),"run",run);
  $("trialNote").textContent=`${label(c)} · ${names()[profile]} vs ${names()[reference]}. Time covers the complete group. TTFT is the median request time to first token in each group.`;
  const headings=["Repeat",...["tok/s","time","TTFT"].flatMap(unit=>
    [refLabel()+" "+unit,names()[profile]+" "+unit]),"Exact outputs"];
  const lines=c.pairs.slice(run*4,run*4+4).map((p,i)=>{
    const a=p[reference], b=p[profile];
    const count=a.token_ids.filter((ids,j)=>matches(ids,b.token_ids[j])<0).length;
    return [`<button data-repeat="${i}">Repeat ${i+1}</button>`,fmt(a.output_tps),fmt(b.output_tps),
      ...[a.elapsed_ms,b.elapsed_ms,median(a.ttft_ms),median(b.ttft_ms)].map(n=>fmt(n)+" ms"),
      `${count} / ${c.batch}`];
  });
  $("trials").innerHTML=table(headings,lines);
  $("repeat").replaceChildren(...lines.map((_,i)=>new Option(i+1,i)));
  $("request").replaceChildren(...Array.from({length:c.batch},(_,i)=>new Option(i+1,i)));
  for (const b of $("trials").querySelectorAll("button")) b.onclick=()=>{
    $("repeat").value=b.dataset.repeat;
    tokens();
  };
  tokens();
}

function tokens() {
  const p=pairAt(), index=Number($("request").value);
  for (const b of $("trials").querySelectorAll("button"))
    b.closest("tr").classList.toggle("active",b.dataset.repeat===$("repeat").value);
  const a=p[reference].token_ids[index], b=p[profile].token_ids[index], first=matches(a,b);
  $("tokenNote").textContent=(first<0?"All 96 IDs match.":"The first difference is at position "+(first+1)+".")+
    " Each mark is one token. Teal means matching IDs and orange means different IDs.";
  $("tokens").innerHTML=a.map((t,i)=>`<i class="${t===b[i]?"":"diff"}" data-position="${i}"></i>`).join("");
  inspect(first<0?0:first);
}
function inspect(position) {
  const row=pairAt(), index=Number($("request").value);
  $("tokens").children[tokenIndex]?.classList.remove("active");
  tokenIndex=Math.min(95,Math.max(0,position));
  $("tokens").children[tokenIndex].classList.add("active");
  $("tokenReadout").innerHTML=`<strong>Token ${tokenIndex+1} / 96</strong>
    <span>${refLabel()} &nbsp;${esc(row[reference].token_ids[index][tokenIndex])}</span>
    <span>${names()[profile]} &nbsp;${esc(row[profile].token_ids[index][tokenIndex])}</span>
    <small>Input SHA-256 &nbsp;${esc(row.inputs[index])}</small>`;
}
$("tokens").onpointermove=$("tokens").onclick=e=>{
  const pos=e.target.dataset.position;
  if(pos!==undefined) inspect(+pos);
};
$("tokens").onkeydown=e=>{
  if(e.key==="ArrowRight" || e.key==="ArrowLeft"){
    e.preventDefault();
    inspect(tokenIndex+(e.key==="ArrowRight"?1:-1));
  }
};
function protocol() {
  const a=model().setups.vllm, b=model().setups.torch;
  const runtime=model().matched?
    `Both engines used PyTorch ${esc(a.torch)} with CUDA ${esc(a.cuda)}. The vLLM community port used TorchInductor mode 3. Torch GPU Inference packed independent prompts. Both used full CUDA decode graphs.`:
    `The vLLM community port used PyTorch ${esc(a.torch)} with CUDA ${esc(a.cuda)} and TorchInductor disabled in mode 0. Torch GPU Inference used PyTorch ${esc(b.torch)} with CUDA ${esc(b.cuda)} and prompt packing disabled. Both used CUDA decode graphs.`;
  const contextLimit=`The per-request context limit was ${int(a.settings.max_model_len)} tokens.`;
  const memory=model().matched && size==="7b"?
    " To fit host memory limits, vLLM reserved 160 MiB for KV and Torch used 160 pages of 16 positions. Both released transient buffers before warmup.":"";
  const precision=size==="7b"?
    "The speed profile uses INT8 KV, FP16 prompt reductions and a refined vocabulary head. The control uses FP16 KV and head with FP32 prompt accumulation. Both read input embeddings from host memory. The community port used Marlin and FlashAttention 2. A verified startup adapter split AWQ conversion into slices before timing. The timed vLLM kernels were unchanged.":
    "Torch used FP16 KV and the FP16 vocabulary head. This run has no separate precision control. The community port used the small checkpoint without the AWQ loading adapter.";
  $("protocol").innerHTML=`<div>
    <p><strong>${esc(b.model)}.</strong> Identical pretokenized prompts, 96 greedy tokens per request, no prefix reuse or lookahead. Each profile ran ${model().rounds.length} launches with four timed repeats per workload and an excluded warmup sweep.${stack==="wave"?" vLLM restarted during round 7 warmup before any timed groups.":""}</p>
    <p>Group timing includes queueing, prefill and delivery of token IDs. It excludes startup, tokenization, detokenization and HTTP. The paired percentages use the median of ratios within matched groups. They can differ from a ratio of the displayed medians.</p>
    <p>CSV exports include every workload in the selected comparison. Each row pairs one request with vLLM. Group timings repeat for each request. Round IDs match the evidence filenames. Repeats, requests and token positions start at one.</p></div>
    <div><p><strong>One Windows host.</strong> vLLM ${esc(a.settings.vllm)}, driver ${esc(a.driver)}, revision ${esc(b.version.slice(0,7))}. ${runtime}</p>
    <p>${contextLimit}${memory} The experiments used different prompt offsets. The original also used different runtime settings. Compare engines within each experiment.</p>
    <p>${precision} The results apply only to these Windows builds and configurations.</p></div>`;
}

function csv() {
  const columns=["model","comparison","evidence_label","batch","prompt_tokens","round","repeat","request","input_sha256","candidate","output_tokens",
    "vllm_group_tps","torch_group_tps","vllm_group_ms","torch_group_ms","vllm_ttft_ms","torch_ttft_ms",
    "first_token_equal","all_ids_equal","first_different_position","vllm_token_ids","torch_token_ids"];
  const rows=[columns];
  for(const c of model().cells) for(const p of c.pairs) for(const key of model().engines.slice(1)) {
    const a=p.vllm,b=p[key];
    p.inputs.forEach((input,i)=>{
      const ids=a.token_ids[i], other=b.token_ids[i], first=matches(ids,other);
      rows.push([model().setups.torch.model,stack,model().label,c.batch,c.length,p.launch,p.repeat+1,i+1,input,names()[key],ids.length,
        a.output_tps,b.output_tps,a.elapsed_ms,b.elapsed_ms,a.ttft_ms[i],b.ttft_ms[i],first!==0,first<0,first<0?"":first+1,
        ids.join(" "),other.join(" ")]);
    });
  }
  const body=rows.map(row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(",")).join("\r\n");
  const a=document.createElement("a");
  a.download="torch-paired-"+size+"-"+stack+".csv";
  a.href=URL.createObjectURL(new Blob([body],{type:"text/csv;charset=utf-8"}));
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}

function other(title,note,body,source) {
  $("otherTitle").textContent=title;
  $("otherNote").textContent=note;
  $("otherBody").innerHTML=body;
  $("source").textContent=source;
}
let rule="strict", filter="different", answerPage=0;
const pageSize=8;
const answerFilters = {
  different:["Different numbers",(a,b)=>a!==null && b!==null && a!==b],
  format:["Strict format failed",(_,__,row)=>row.strict.includes(null)],
  speed:["Only speed correct",(a,b,row)=>a!==row.gold && b===row.gold],
  control:["Only control correct",(a,b,row)=>a===row.gold && b!==row.gold],
  both:["Both correct",(a,b,row)=>a===row.gold && b===row.gold],
  neither:["Neither correct",(a,b,row)=>a!==row.gold && b!==row.gold],
  divergent:["Same number, different tokens",(a,b,row)=>a!==null && a===b && !row.identical],
  all:["All questions",()=>true]
};
const filtered = key => data.answers.rows.filter(row=>answerFilters[key][1](...row[rule],row));
const points = n => (n<0?"−":n>0?"+":"")+fmt(Math.abs(n));

function answers() {
  const {scores,rows}=data.answers, {control,speed,joint,ci95_pp,speed_minus_control_pp:delta}=scores[rule];
  const primary=rule==="strict", [low,high]=ci95_pp;
  $("source").textContent="evidence/answers/summary.json · test-{control,speed}-*.json · docs/ANSWERS_PROTOCOL.md";
  $("answerRates").innerHTML=[["control","Precision control",control],["torch","Speed",speed]].map(([key,name,arm])=>
    `<div data-engine="${key}"><span>${name}</span><strong>${fmt(100*arm.correct/arm.n)}%</strong>
      <div>${int(arm.correct)} / ${int(arm.n)} correct</div></div>`).join("");
  $("ruleNote").textContent=primary?
    `The final line must contain #### followed by the correct number. The format check failed for ${int(control.malformed)} control and ${int(speed.malformed)} speed responses.`:
    `The last number on the final nonempty line can be unrelated to the answer. Numbers were missing from ${control.malformed} control and ${speed.malformed} speed responses.`;
  $("pairedOutcomes").innerHTML=`<table aria-label="Paired scoring outcomes">
    <thead><tr><th>Paired outcomes</th><th>Speed correct</th><th>Speed failed</th></tr></thead>
    <tbody><tr><th scope="row">Control correct</th><td>${int(joint.both_correct)}</td><td>${int(joint.control_only)}</td></tr>
    <tr><th scope="row">Control failed</th><td>${int(joint.speed_only)}</td><td>${int(joint.both_wrong)}</td></tr></tbody></table>`;
  const axis=v=>25*(v+2);
  $("contrast").innerHTML=`<div class="eyebrow">Speed minus control</div>
    <div><strong>${points(delta)}</strong> percentage points</div>
    <p>${joint.speed_only} correct only with speed · ${joint.control_only} only with control</p>
    <div class="answerCI"><div class="pairRow">Paired 95% interval <strong>[${points(low)}, ${points(high)}]</strong></div>
    <div aria-hidden="true" class="answerAxis"><span class="interval" style="--start:${axis(low)}%;--width:${axis(high)-axis(low)}%;--mid:${axis(delta)}%"></span>
    <div class="pairRow"><span>−2</span><span>0</span><span>+2</span></div></div></div>
    <p>${primary?
      `The lower limit ${low>-2?"clears":"does not clear"} the −2 point tolerance.`:
      "This check uses the same outputs. The tolerance applies only to strict scoring."}
      ${low<=0 && high>=0?"The interval includes zero, so either profile could be more accurate.":""}</p>`;
  $("agreement").innerHTML=`Of ${int(rows.length)} pairs, <strong>${int(joint.answer_equal)}</strong> gave the same number, including matching errors. <strong>${int(joint.continuation_equal)}</strong> generated identical token sequences.`;
  $("answerFilter").replaceChildren(...Object.entries(answerFilters).map(([key,[name]])=>
    new Option(name+" · "+int(filtered(key).length),key)));
  $("answerFilter").value=filter;
  $("answerKey").textContent="Test IDs start at zero. ✓ marks a match to the reference. A dash means no number met the selected rule."+
    (primary?"":" An asterisk marks a strict-format failure.");
  answerTable();
}

function answerTable() {
  const rows=filtered(filter), begin=answerPage*pageSize, end=Math.min(begin+pageSize,rows.length);
  const lines=rows.slice(begin,end).map(row=>{
    const values=row[rule].map((v,i)=>{
      const equal=v===row.gold, failed=rule==="diagnostic" && row.strict[i]===null;
      return `<span class="${equal?"correct":""}">${equal?"✓ ":""}${v===null?"—":esc(v)}${failed?"*":""}</span>`;
    });
    return [row.id,esc(row.gold),...values,row.identical?"Identical":"Different"];
  });
  $("answerRows").innerHTML=table(["Test ID","Reference","Control","Speed","Token sequences"],lines);
  $("answerRange").textContent=`${int(begin+1)}–${int(end)} of ${int(rows.length)} pairs`;
  $("prevAnswers").disabled=begin===0;
  $("nextAnswers").disabled=end===rows.length;
}
group("rule","rule",key=>{rule=key;answerPage=0;answers();});
$("answerFilter").onchange=e=>{filter=e.target.value;answerPage=0;answerTable();};
$("prevAnswers").onclick=()=>{answerPage--;answerTable();};
$("nextAnswers").onclick=()=>{answerPage++;answerTable();};

function quality() {
  const {teacher,profiles,sources,torch}=data[size].quality;
  const q=profiles[0][phase];
  const lo=Math.min(0,...profiles.map(p=>p[phase].ppl_pct_block_ci95[0]));
  const hi=Math.max(0,...profiles.map(p=>p[phase].ppl_pct_block_ci95[1]));
  const axis=v=>100*(v-lo)/(hi-lo);
  const rows=profiles.map(p=>{
    const v=p[phase], [l,r]=v.ppl_pct_block_ci95;
    const style=`--start:${axis(l)}%; --width:${axis(r)-axis(l)}%; --mid:${axis(v.ppl_pct)}%`;
    return [esc(p.kv.toUpperCase()),esc(p.head==="refine"?"Refined":p.head.toUpperCase()),int(p.kv_bytes_token),
      fmt(v.ppl,4),signed(v.ppl_pct,3),`<span class="interval" style="${style}"></span>`,
      `[${signed(l,3)}, ${signed(r,3)}]`,fmt(v.argmax_equal*100)+"%"];
  });
  const tableHTML=scroll(["KV","Output head","KV bytes/token","Perplexity","Change","Paired 95% interval","Interval limits","Top-1 agreement"],rows);
  const positive=q.n/teacher.count;
  other("Teacher-forced precision",
    `This separate precision check ran on PyTorch ${torch}. Each model sees the same preceding tokens. The reference uses Transformers ${teacher.transformers} with dense FP16 decoder layers and SDPA. The comparison covers ${int(q.n)} positions over ${teacher.count} held-out WikiText-2 blocks of ${positive} scored positions each.`,
    `<div class="subhead"><strong>${fmt(q.teacher_ppl,4)}</strong><span>Reference perplexity · lower is better</span></div>
    ${tableHTML}
    <p>The interval markers share a scale from ${signed(lo,3)} to ${signed(hi,3)}. The line marks the observed perplexity change. Limits are paired block intervals.</p>
    <div class="takeaway"><span class="overline">How to read this</span><p>Top-1 agreement compares the predicted token ID with the FP16 reference at each position. In direct inference, each engine feeds back its own output. A single early difference can change every later prediction.</p></div>
    <div id="protocolQuality"><p>${size==="7b"?"The FP16 control uses FP32 prompt accumulation. INT8 and INT4 use the refined head and FP16 prompt reductions. The comparison changes multiple settings.":"All profiles retain the FP16 output head. Only the FP16 KV profile appears in the direct timing comparison."} These checks measure prediction fidelity on a fixed sample. They do not establish downstream task accuracy.</p></div>`,
    sources.map(s=>"evidence/confirm-"+s+".json").join(" · "));
}

const trafficArms=["vllm","bounded","torch"];
const trafficNames=["vLLM","Bounded","Speed"];
let scenario="arrivals", traceRun=0, traceIndex=0;
const traceRows=()=>data.traffic[scenario].rounds[traceRun];
const schedule={
  arrivals:"24 requests arrived 150 ms apart. Inputs ranged from 128 to 1,024 tokens, with two documents supplying shared prefixes.",
  independent:"16 unrelated 768-token prompts arrived together. No request shared a cached prefix.",
  shared:"16 prompts arrived together, each with the same 640-token prefix and a distinct 128-token suffix."
};
function traffic() {
  const stats=data.traffic[scenario].summary, base=stats.vllm;
  $("source").textContent="evidence/traffic/summary.json · traffic-{vllm,bounded,torch}-{1,2,3}.json · docs/TRAFFIC.md";
  $("trafficNote").textContent=schedule[scenario]+" The table combines three rounds of scheduled local traffic with 64 output tokens per request.";
  const peak=Math.max(...trafficArms.map(key=>stats[key].tokens_per_s));
  $("trafficStats").innerHTML=table(["Engine","Output tok/s","vs vLLM","First token p50","First token p95","Longest gap","Met target","Exact outputs"],
    trafficArms.map(key=>{
      const t=stats[key];
      return [names()[key],`<span class="relative" data-engine="${key}"><i style="width:${100*t.tokens_per_s/peak}%"></i></span> ${fmt(t.tokens_per_s)}`,
        key==="vllm"?"—":signed(100*(t.paired_ratio-1)),int(t.ttft_ms)+" ms",int(t.ttft_p95_ms)+" ms",
        fmt(t.max_gap_ms,1)+" ms",t.meets_target+" / "+t.requests,key==="vllm"?"—":t.identical+" / "+t.requests];
    }));
  $("reuse").innerHTML=`All three engines reported <strong>${int(base.hit_tokens)} of ${int(base.prompt_tokens)} input tokens reused (${+(base.hit_rate*100).toFixed(3)}%)</strong>. Each request had the same hit count across engines.`;
  traceTimeline();
}

function traceTimeline() {
  const rows=traceRows();
  const limit=Math.ceil(Math.max(...rows.flatMap(r=>trafficArms.map(key=>r[key].finish)))/1000);
  const scale=ms=>ms/(limit*10)+"%";
  const stats=data.traffic[scenario].summary;
  $("timeScale").innerHTML="<span>ID</span>"+trafficArms.map((key,i)=>
    `<div><b>${trafficNames[i]}</b><span>${fmt(stats[key].rates[traceRun])} tok/s</span>
      <div class="pairRow"><span>0 s</span><span>${limit} s</span></div></div>`).join("");
  $("timelines").innerHTML=rows.map((row,i)=>
    `<button data-trace="${i}" aria-label="Inspect request ${i+1}"><span>${String(i+1).padStart(2,"0")}</span>`+
      trafficArms.map(key=>{
        const {first,finish}=row[key];
        return `<span class="timeLane"><i style="left:${scale(row.due)};width:${scale(first-row.due)}"></i>
          <b style="left:${scale(first)};width:${scale(finish-first)}"></b></span>`;
      }).join("")+"</button>").join("");
  for(const b of $("timelines").children) b.onclick=()=>inspectTrace(+b.dataset.trace);
  inspectTrace(Math.min(traceIndex,rows.length-1));
}

function inspectTrace(index) {
  traceIndex=index;
  const row=traceRows()[index];
  pressed($("timelines").children,"trace",index);
  $("trafficReadout").innerHTML=`<div class="traceMeta"><strong>Request ${index+1}</strong>
    <span>Arrival ${fmt(row.due/1000,3)} s</span><span>${int(row.reused)} / ${int(row.tokens)} input tokens reused</span></div>
    <div class="traceFacts">${trafficArms.map((key,i)=>{
      const r=row[key];
      return `<div><b>${trafficNames[i]}</b><span>First ${fmt(r.first/1000,3)} s</span>
        <span>Finish ${fmt(r.finish/1000,3)} s</span><span>Wait ${int(r.first-row.due)} ms</span>
        <span>Max gap ${fmt(r.gap,1)} ms</span></div>`;
    }).join("")}</div>`;
}
group("scenarios","scenario",key=>{scenario=key;traceIndex=0;traffic();});
group("traceRuns","round",key=>{traceRun=+key;traceTimeline();});

function promptComparison() {
  const trials=data.promptPairs;
  const groups=[...new Set(trials.map(r=>r.length))].map(length=>{
    const pairs=trials.filter(r=>r.length===length);
    const time=arm=>median(pairs.map(r=>r[arm].ttft_ms));
    const peak=arm=>Math.max(...pairs.map(r=>r[arm].peak_bytes))/2**20;
    return {length,sdpa:time("sdpa"),tiled:time("tiled"),sdpaPeak:peak("sdpa"),tiledPeak:peak("tiled"),
      ratio:median(pairs.map(r=>r.sdpa.ttft_ms/r.tiled.ttft_ms))};
  });
  const end=groups.at(-1), delta=end.sdpa-end.tiled;
  const rows=groups.map(r=>[int(r.length),fmt(r.sdpa,1),fmt(r.tiled,1),
    `<span class="relative"><i style="width:${100*(1-r.tiled/r.sdpa)}%"></i></span> ${fmt(100*(1-r.tiled/r.sdpa),1)}%`,
    fmt(r.ratio,3)+"×",int(r.sdpaPeak),int(r.tiledPeak)]);
  return `<div id="promptResult" class="takeaway"><span class="overline">${int(end.length)} tokens</span>
    <p>Median time to first token fell from <strong>${fmt(end.sdpa/1000)} s</strong> with SDPA to <strong>${fmt(end.tiled/1000)} s</strong> with tiled attention, saving <strong>${fmt(delta/1000)} s</strong>.</p></div>
    ${scroll(["Input tokens","SDPA (ms)","Tiled (ms)","Time saved","Paired speedup","SDPA peak (MiB)","Tiled peak (MiB)"],rows,"promptPairs")}
    <p>All 30 responses returned the expected label. Both paths generated identical token IDs in every pair. Times are medians over three depths. Speedup is the median of paired ratios. Peak allocation includes the model and cache.</p>
    <div class="heading tokenTitle"><h3>Inspect a matched pair</h3>
    <label class="inputs">Prompt <select id="pairChoice">${trials.map((r,i)=>`<option value="${i}">${int(r.length)} tokens · ${int(r.depth*100)}% depth</option>`).join("")}</select></label></div>
    <div id="promptDetail" aria-live="polite"></div>`;
}

function context() {
  const r=data.retrieval;
  const lengths=[...new Set(r.results.map(v=>v.length))], depths=[...new Set(r.results.map(v=>v.depth))];
  const rows=lengths.map(length=>[int(length),...depths.map(depth=>{
    const index=r.results.findIndex(v=>v.length===length && v.depth===depth);
    const v=r.results[index];
    return `<button data-probe="${index}" aria-pressed="false"><b>${v.exact?"✓":"×"} ${esc(v.output)}</b><span>${fmt(v.ttft_ms/1000,3)} s</span></button>`;
  })]);
  const earlier=median(r.results.filter(v=>v.length===32000).map(v=>v.ttft_ms))/1000;
  other("Long context · matched prompt attention",
    "The same 15 prompts ran through both attention paths on 7B AWQ. Both used a file-backed vocabulary head, INT8 KV and disabled graph replay.",
    `${promptComparison()}
    <h3 id="earlierTitle">Earlier retrieval test · unpaired</h3>
    <p>The earlier ${fmt(earlier)} s median at 32,000 tokens used a different output head and enabled graph replay. Only the matched SDPA run above provides a baseline for tiled attention. Choose a cell to inspect the original retrieval result.</p>
    <div class="subhead"><strong>${r.results.filter(v=>v.exact).length} / ${r.results.length}</strong><span>Exact responses · 7B AWQ with INT8 KV</span></div>
    ${scroll(["Input tokens",...depths.map(d=>fmt(d*100,0)+"% depth")],rows,"retrieval")}
    <div id="probe"></div>
    <p>The run used ${int(r.gpu_pages)} physical pages, ${fmt(r.gpu_kv_mib,1)} MiB of GPU KV storage and ${int(r.chunk)}-token chunks. The answers are short. One observation per cell is too little to estimate a distribution or general long-document accuracy.</p>`,
    "evidence/long-prompt/case-00…14.json · docs/PROMPT_ATTENTION.md · evidence/retrieval-7b-v2.json");
  $("pairChoice").value="14";
  $("pairChoice").onchange=()=>{
    const pair=data.promptPairs[+$("pairChoice").value];
    $("promptDetail").innerHTML=`<strong>Both returned ${esc(pair.label)}</strong><span>SDPA ${fmt(pair.sdpa.ttft_ms,1)} ms</span>
      <span>Tiled ${fmt(pair.tiled.ttft_ms,1)} ms</span><span>${fmt(pair.sdpa.ttft_ms/pair.tiled.ttft_ms,3)}× speedup</span>`;
  };
  $("pairChoice").onchange();
  const buttons=document.querySelectorAll("[data-probe]");
  const show=index=>{
    pressed(buttons,"probe",index);
    const v=r.results[index];
    const facts=[["Input",int(v.length)],["Target position",int(v.at)],["Expected",v.expected],["Returned",v.output],
      ["Total time",fmt(v.total_ms/1000,3)+" s"],["Peak allocation",fmt(v.peak_allocated_mib,1)+" MiB"]];
    $("probe").innerHTML=facts.map(([label,value])=>`<span><b>${label}</b>${esc(value)}</span>`).join("");
  };
  for (const b of buttons) b.onclick=()=>show(+b.dataset.probe);
  show(r.results.length-1);
}

function lookup() {
  const tests=data.lookup;
  const peak=Math.max(...tests.map(t=>t.on/t.off));
  const rows=tests.map(v=>[esc(v.name),v.length,fmt(v.off),fmt(v.on),
    `<span class="relative"><i style="width:${100*v.on/v.off/peak}%"></i></span> ${fmt(v.on/v.off,2)}×`,
    `${v.accepted} / ${v.proposed}`,`${v.matched} / ${v.n}`]);
  other("Prompt lookup",
    "The engine can propose up to seven tokens from a matching prompt fragment and verify them against the model. This separate test compares that setting with lookup disabled on eight prompts, each repeated three times.",
    `<div class="subhead"><strong>${sum(tests,"matched")} / ${sum(tests,"n")}</strong><span>Complete token sequences matched the lookup-off run</span></div>
    ${scroll(["Prompt","Input tokens","Off tok/s","On tok/s","Rate ratio","Accepted / proposed","Exact outputs"],rows)}
    <p>The rate ratio divides median wall-clock throughput with lookup by the median without it. Outputs can stop before the 96-token cap. The largest gains occurred on repetitive examples. The direct vLLM comparison used no lookup.</p>`,
    "evidence/lookahead-7b.json");
}
function http() {
  const d=data.http;
  const rows=[...d.summary].sort((a,b)=>a.prompt-b.prompt).map(v=>[int(v.prompt),esc(v.engine==="torch-gpu"?"Torch":"llama.cpp"),
    v.valid+" / "+v.n,fmt(v.end_to_end_tps.median),fmt(v.ttft_ms.median),fmt(v.decode_tps.median),fmt(v.elapsed_ms.median)]);
  other("HTTP streaming comparison",
    "These measurements compare the Torch 7B AWQ server with INT8 KV against llama.cpp running a Q4_K_M GGUF with FP16 KV. The checkpoint formats and arithmetic differ. Each request was sent to a local server over HTTP.",
    `<div class="subhead"><strong>${d.tokens} tokens</strong><span>One request at a time · ${d.rounds} launches × ${d.per_round} repeats per prompt length</span></div>
    ${scroll(["Input tokens","Server","Valid trials","Total tok/s","First text (ms)","Decode tok/s","Total time (ms)"],rows)}
    <p>Medians include client-visible streaming overhead. First text ends at the first nonempty text event, decode rate spans the remaining intervals, and total time includes the completion marker. The direct API trials use different boundaries and 96 output tokens.</p>`,
    "evidence/paired-7b-tiled.json");
}

group("stack","stack",key=>{
  stack=key;
  if(!model().engines.includes(profile)) profile="torch";
  run=0;
  render();
});
group("model","size",key=>{
  if(size!==key) { size=key;stack=latest();run=0; }
  profile="torch";
  reference="vllm";
  if(size==="small" && !["direct","quality"].includes(view)) view="direct";
  render();
});
group("metric","metric",key=>{metric=key;chart();detail();});
group("phase","phase",key=>{phase=key;quality();});
group("launch","run",key=>changeRun(+key));
for(const button of document.querySelectorAll("nav button"))
  button.onclick=()=>{view=button.dataset.view;render();};
$("reference").onchange=e=>{reference=e.target.value;detail();};
$("profile").onchange=e=>{profile=e.target.value;detail();};
$("repeat").onchange=$("request").onchange=tokens;
$("download").onclick=csv;
$("perRow").onchange=chart;
function scrollHints() {
  for(const box of document.querySelectorAll(".scroll")) {
    const overflow=box.scrollWidth>box.clientWidth+1;
    box.classList.toggle("wide",overflow);
    box.tabIndex=overflow?0:-1;
  }
}
new ResizeObserver(scrollHints).observe(document.querySelector("main"));
new MutationObserver(scrollHints).observe(document.querySelector("main"),{childList:true,subtree:true});
render();
