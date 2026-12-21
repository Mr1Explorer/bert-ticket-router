"use strict";
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
})[c]);
const pct = (value, digits = 1) => value == null ? "—" : (value * 100).toFixed(digits) + "%";
const fmt = (value) => Number(value).toFixed(4);
const samples = [
  "我下错单了，麻烦帮我取消这个订单。",
  "鞋子我打算留下了，怎么取消退货申请？",
  "我不小心点了退款，能不能撤销退款申请？",
  "上次说的那个问题，后来怎么样了？"
];
const fixtures = [
  "我刚下的订单收货地址填错了，能改一下吗？",
  "显示已经签收了，可是我根本没收到包裹。",
  "我想改一下地址，另外还要补开发票。",
  samples[3]
];
const states = {review:"需复核", routed:"已分流", reviewed:"已复核"};
const modeName = {student:"BiLSTM", teacher:"BERT", cascade:"BiLSTM → BERT"};
const labels = {bert:"BERT · FP32",bert_int8:"BERT · INT8",cascade:"两级分流",distilled:"BiLSTM · 扩展蒸馏",soft:"BiLSTM · 标签集蒸馏",
  hard:"BiLSTM · 原始标签",logistic:"TF-IDF + 逻辑回归",fasttext:"FastText",rules:"关键词规则",random_forest:"随机森林"};
let meta, report, activeTicket, lastMessage, requestKey;
let state = "all", offset = 0, generation = 0, pageSeq = 0;
let busy = false, ready = false, inputTimer, toastTimer;
const limit = 8;

async function api(path, body, key) {
  const headers = body ? {"Content-Type":"application/json"} : {};
  if (key) headers["Idempotency-Key"] = key;
  const response = await fetch(path,body ? {method:"POST",headers,body:JSON.stringify(body)} : {});
  const data = await response.json();
  if (!response.ok) {
    const reason = typeof data.detail === "string" ? data.detail :
      response.status === 422 ? "请填写有效内容，勿仅输入号码或符号。" : "请求未能完成，请稍后再试。";
    throw new Error(reason);
  }
  return data;
}

function toast(text) {
  clearTimeout(toastTimer);
  $("#toast").hidden = false;
  $("#toast").textContent = text;
  toastTimer = setTimeout(() => $("#toast").hidden = true, 3500);
}

function bar(title, score, detail) {
  const width = Math.max(0,Math.min(100, Number(score)*100));
  return '<div class="bar"><span>'+esc(title)+'</span><div class="rail"><i style="width:'+
    width+'%"></i></div><span>'+esc(detail)+'</span></div>';
}

function showResult(p) {
  const manual = p.action === "review";
  const path = p.path.map(k=>modeName[k]).join(" → ");
  $("#action").className = "tag " + (manual ? "review" : "ok");
  $("#action").textContent = manual ? "需人工复核" : "可自动分流";
  $("#result").innerHTML = '<div class="routeheadline"><span>'+esc(p.title)+
    '</span><svg><use href="#arrow"/></svg><strong class="'+(manual?"manual":"")+'">'+esc(p.queue)+'</strong></div>'+
    '<div class="bars">'+p.top3.map(s=>bar(s.title,s.score,pct(s.score))).join("")+'</div>'+
    '<div class="card-end"><b>'+esc(path)+'</b><span>'+esc(manual ? p.reason : "达到分流门槛")+
    ' · '+(p.threshold > 1 ? "仅人工" : "阈值 "+pct(p.threshold))+'</span></div>';
}

function messageChanged(delay=300) {
  clearTimeout(inputTimer);
  ready=false;
  const id = ++generation;
  const raw = $("#message").value;
  $("#counter").textContent = raw.length + " / 500";
  $("#submit").disabled = true;
  $("#action").className = "tag";
  $("#action").textContent = raw.trim() ? "识别中" : "请输入消息";
  if(!raw.trim()) {
    $("#result").innerHTML = '<div class="empty">输入一条买家消息，即可预览分流结果。</div>';
    return;
  }
  $("#result").innerHTML = '<div class="empty">正在分析消息…</div>';
  inputTimer=setTimeout(async()=>{
    try {
      const prediction = await api("/api/predict",{text:raw});
      if (id !== generation) return;
      showResult(prediction);
      ready=true;
      $("#submit").disabled = busy;
    } catch(e) {
      if (id !== generation) return;
      $("#action").textContent="无法预览";
      $("#result").innerHTML='<div class="empty">'+esc(e.message)+'</div>';
    }
  },delay);
}

function setMessage(value) {
  $("#message").value=value;
  messageChanged(0);
  $("#message").focus();
}

async function loadQueue(nextState=state,nextOffset=offset) {
  const id=++pageSeq;
  const page=await api("/api/tickets?state="+nextState+"&limit="+limit+"&offset="+nextOffset);
  if (id !== pageSeq) return;
  if (!page.items.length && nextOffset>0) return loadQueue(nextState,0);
  state=nextState; offset=nextOffset;
  for (const b of $$("[data-state]")) {
    b.classList.toggle("active", b.dataset.state===state);
    b.setAttribute("aria-pressed",b.dataset.state===state);
    b.querySelector("span").textContent=page.counts[b.dataset.state];
  }
  $("#nothing").hidden=page.items.length>0;
  $("#nothing span").textContent=page.counts.all===0 ? "队列为空。创建一张工单，或载入 4 条示例体验分流。" : "当前筛选条件下暂无工单。";
  $("#rows").replaceChildren();
  for(const t of page.items) {
    const time = new Date(t.created_at);
    const tr=document.createElement("tr");
    tr.innerHTML='<td title="'+esc(time.toLocaleString("zh-CN"))+'">'+esc(time.toLocaleTimeString("zh-CN",{hour12:false}))+'</td>'+
      '<td title="'+esc(t.text)+'">'+esc(t.text)+'</td><td>'+esc(t.prediction.title)+'</td>'+
      '<td>'+pct(t.prediction.confidence)+'</td><td>'+esc(t.queue)+'</td><td><span class="tag '+esc(t.state)+'">'+
      esc(states[t.state])+'</span></td><td><button class="link">'+(t.state==="review"?"复核":t.state==="reviewed"?"详情":"查看 / 纠正")+'</button></td>';
    tr.querySelector("button").onclick=()=>showTicket(t);
    $("#rows").append(tr);
  }
  $(".pager").hidden=page.total<=limit;
  $("#page").textContent=(1+offset/limit)+" / "+Math.ceil(page.total/limit);
  $("#prev").disabled=offset===0;
  $("#next").disabled=offset+limit>=page.total;
}

function showTicket(t){
  activeTicket=t;
  const p=t.prediction;
  const facts = [
    ["工单编号",t.id.slice(0,12).toUpperCase()],["推理过程",p.path.map(k=>modeName[k]).join(" → ")],
    ["模型建议",p.title+" · "+pct(p.confidence)],["初始判定",p.reason],["当前队列",t.queue],
    ["当前状态",states[t.state]],["模型版本",p.version]
  ];
  if(t.state==="reviewed")facts.push(["复核结论",t.final_title]);
  $("#ticketInfo").innerHTML='<p>'+esc(t.text)+'</p><dl>'+facts.map(([k,v])=>'<dt>'+esc(k)+'</dt><dd>'+esc(v)+'</dd>').join("")+'</dl>';
  $("#approve").hidden=t.state==="reviewed";
  $("#choice").value=p.label;
  updateChoice();
  $("#detail").showModal();
}

function updateChoice(){
  const id=$("#choice").value;
  $("#outcome").textContent="提交后分至 "+(id==="x"?"综合人工组":meta.intents[id].queue);
}

async function saveReview(e) {
  e.preventDefault();
  const t=activeTicket;
  const b=$("#approve button");
  b.disabled=true;
  try{
    await api("/api/tickets/"+encodeURIComponent(t.id)+"/review",{revision:t.revision,label:$("#choice").value});
    $("#detail").close();
    toast("复核已保存，原始预测仍可在详情中查看。");
  }catch(err){ $("#detail").close(); toast(err.message); }
  finally{ b.disabled=false; }
  await loadQueue();
}

async function submitTicket(e) {
  e.preventDefault();
  if(busy||$("#submit").disabled) return;
  const raw=$("#message").value.trim();
  if(!requestKey || lastMessage!==raw) {
    requestKey=crypto.randomUUID();
    lastMessage=raw;
  }
  $("#submit").disabled=true; busy=true;
  try {
    const t=await api("/api/tickets",{text:raw},requestKey);
    requestKey=null;
    toast("已创建工单 · "+t.queue);
    await loadQueue("all",0);
  } finally {busy=false; $("#submit").disabled=!ready;}
}

async function addSamples(){
  $("#seed").disabled=true;
  try {
    for(const [i,text] of fixtures.entries()) await api("/api/tickets",{text},"example-v1-"+i);
    await loadQueue("all",0);
    toast("示例已载入，重复点击不会重复创建。");
  } finally {$("#seed").disabled=false;}
}

function classTable(){
  const m=report.models[$("#which").value];
  const codes=Object.keys(report.labels);
  $("#classes").innerHTML=codes.map((code,i)=>{
    const row=m.per_label[code];
    const bad=m.confusion[i].map((count,j)=>({count,j})).filter(o=>o.j!==i&&o.count>0).sort((a,b)=>b.count-a.count)[0];
    return '<tr><td>'+esc(report.labels[code])+'</td><td>'+row.support+'</td><td>'+pct(row.precision)+
      '</td><td>'+pct(row.recall)+'</td><td>'+fmt(row.f1)+'</td><td>'+
      (bad ? esc(report.labels[codes[bad.j]])+" · "+bad.count+" 条" : "—")+'</td></tr>';
  }).join("");
}

async function renderReport(){
  if(report) return;
  report=await api("/api/report");
  $("#versionNote").textContent="固定评测版本 "+report.model_version+" · 分流指标采用两级策略，与本机队列无关。"+
    (meta.version!==report.model_version ? " 本机模型版本不同。" : "");
  const r=report.routing.cascade, n=report.n, m=report.models;
  const values=[
    ["BERT · Macro-F1",fmt(m.bert.macro_f1),n+" 条，13 类等权平均"],
    ["自动分流覆盖率",pct(r.auto_coverage),r.auto+" / "+n+" 条自动分流"],
    ["自动分流准确率",pct(r.precision,2),r.correct_auto+" / "+r.auto+" 条分类正确"],
    ["需人工复核",r.review+" 条",pct(r.review/n)+" 的消息进入复核"]
  ];
  $("#metrics").innerHTML=values.map(([k,v,note])=>'<div class="card"><span>'+k+'</span><strong>'+v+'</strong><small>'+note+'</small></div>').join("");
  $("#models").className="bars";
  $("#models").innerHTML=Object.keys(labels).map(k=>bar(labels[k],m[k].macro_f1,fmt(m[k].macro_f1))).join("");
  const lines=[["小模型直接分流",r.early_auto],["交给 BERT 复判",r.teacher_calls],
    ["BERT 复判后自动分流",r.auto-r.early_auto],["最终交人工复核",r.review],["自动分流中判断错误",r.incorrect_auto]];
  $("#distribution").innerHTML=lines.map(([k,v])=>'<div class="kpirow"><span>'+k+'</span><strong>'+v+' 条</strong></div>').join("")+
    '<p class="note">BiLSTM 先判断，BERT 再复判。复判后的消息会进入自动分流或人工复核，因此各行数量有重叠。<br>统计范围为 800 条 AI 辅助标注的独立测试消息。</p>';
  for(const [k,v] of Object.entries(labels)) $("#which").add(new Option(v,k));
  classTable();
}

async function showPage(){
  const showReport=location.hash==="#report";
  $("#desk").hidden=showReport;
  $("#report").hidden=!showReport;
  for(const link of $$("nav a")){
    const selected=link.hash===(showReport?"#report":"#desk");
    link.classList.toggle("active",selected);
    if(selected)link.setAttribute("aria-current","page");else link.removeAttribute("aria-current");
  }
  if(showReport)await renderReport();
}

const safe=fn=>(...args)=>Promise.resolve(fn(...args)).catch(e=>toast(e.message));
async function init(){
  $("#about").addEventListener("click",e=>{if(e.target===$("#about")) $("#about").close();});
  $("#help").onclick=()=>$("#about").showModal();
  meta=await api("/api/meta");
  $("#lamp").classList.add("on");
  $("#health").textContent="本地服务正常";
  $("#engine").textContent=modeName[meta.mode]+"   /   本地推理";
  for(const [key,value] of Object.entries(meta.intents)) $("#choice").add(new Option(value.title,key));
  $("#choice").onchange=updateChoice;
  $("#approve").onsubmit=safe(saveReview);
  $("#form").onsubmit=safe(submitTicket);
  $("#which").onchange=classTable;
  $("#message").oninput=()=>messageChanged();
  $("#clear").onclick=()=>setMessage("");
  $("#refresh").onclick=safe(()=>loadQueue());
  $("#seed").onclick=safe(addSamples);
  $("#prev").onclick=safe(()=>loadQueue(state,Math.max(offset-limit,0)));
  $("#next").onclick=safe(()=>loadQueue(state,offset+limit));
  for(const b of $$("[data-sample]")) b.onclick=()=>setMessage(samples[Number(b.dataset.sample)]);
  for(const b of $$("[data-state]")) b.onclick=safe(()=>loadQueue(b.dataset.state,0));
  window.addEventListener("hashchange",safe(showPage));
  messageChanged(0);
  await Promise.all([loadQueue(),showPage()]);
}
init().catch(e=>{ $("#lamp").classList.remove("on"); $("#health").textContent="连接异常";toast(e.message); });
