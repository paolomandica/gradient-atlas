'use strict'
const $=s=>document.querySelector(s)
const icon=(id,size=18)=>`<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[id]||icons.layers}</svg>`
const titles=['Overview','Foundations','Data preparation','Modern architectures','Pre-training','Training at scale','Mid-training','Supervised fine-tuning','Preference learning','RL fundamentals','RL algorithms','Reasoning & agents','Distillation','Evaluation & inference','Model explorer']
const symbols='house blocks database network layers cpu git-branch sliders-horizontal scale orbit workflow bot repeat-2 chart-no-axes-combined telescope'.split(' ')
const nav={home:'Overview',library:'Method library',models:'Model explorer',saved:'Bookmarks'}
const links=['layout-dashboard','book-open','boxes','bookmark']
const pad=i=>String(i).padStart(2,'0')
const escapeHTML=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const siteName=document.title
// Keep the original key so returning readers retain progress and bookmarks.
const key='llmAcademy.v1'
let progress={done:[],saved:[],last:'1/0',collapsed:false}
try {Object.assign(progress,JSON.parse(localStorage.getItem(key)))}catch{}
const save=()=>{try{localStorage.setItem(key,JSON.stringify(progress))}catch{}}
const methods=Object.entries(course).flatMap(([c,v])=>v.lessons.map((lesson,i)=>({...lesson,c:+c,id:c+'/'+i})))
const items=[...methods,...models.map((m,i)=>({name:m.name,why:m.summary,c:14,id:'models/'+i}))]
const complete=c=>course[c].lessons.every((_,i)=>progress.done.includes(c+'/'+i))
const path=()=>location.hash.slice(1)||'home'
const main=$('main')
const bookmark=id=>`<button class="square save" data-save="${id}" aria-label="Bookmark" title="Bookmark" aria-pressed="${progress.saved.includes(id)}">${icon('bookmark')}</button>`
function chrome(){
  const railScroll=$('nav')?.scrollTop||0
  const [p]=path().split('/'),count=progress.done.length,percent=Math.round(100*count/methods.length)
  document.body.classList.toggle('collapsed',progress.collapsed)
  $('#rail').innerHTML=`<a href="#home" class="brand"><img width="34" src="assets/logo.svg" alt="">${escapeHTML(siteName)}</a>
    <nav>${Object.entries(nav).map(([v,name],i)=>`<a class="${p===v?'active':''}" href="#${v}">${icon(links[i])}${name}${i===3&&progress.saved.length?`<small>${progress.saved.length}</small>`:''}</a>`).join('')}
    <div class="railTitle">COURSE CHAPTERS</div>
    ${titles.slice(1).map((t,i)=>`<a class="chapter ${+p===i+1?'active':''}" href="#${i===13?'models':(i+1)+'/0'}"><span>${i!==13&&complete(i+1)?icon('circle-check',15):pad(i+1)}</span>${t}</a>`).join('')}</nav>
    <div class="progress"><div>Your progress <b>${percent}%</b></div><progress value="${count}" max="${methods.length}"></progress><small>${count} of ${methods.length} lessons complete</small></div>`
  $('nav').scrollTop=railScroll
  $('header').innerHTML=`<button id="menu" class="square" aria-label="Toggle navigation">${icon('panel-left')}</button>
    <a href="#home"><span class="courseLabel">Course</span><span class="siteLabel">${escapeHTML(siteName)}</span></a>
    ${icon('chevron-right',14)}<strong>${nav[p]||titles[p]||'Overview'}</strong>
    <button id="search">${icon('search',16)}<span>Search course...</span><kbd>Ctrl K</kbd></button>`
  $('#menu').onclick=()=>{
    if(matchMedia('(max-width: 930px)').matches) document.body.classList.toggle('open')
    else {progress.collapsed=!progress.collapsed;save();chrome()}
  }
  $('#search').onclick=search
}
function home(){
  const stages=[[4,'Pre-training','Learn patterns from raw text.'],[7,'Supervised fine-tuning','Follow instructions by example.'],[8,'Preference learning','Compare better and worse answers.'],[9,'Reinforcement learning','Improve through reward signals.']]
  main.innerHTML=`<section class="hero">
    <div class="wave"><canvas aria-hidden="true"></canvas></div>
    <div class="eyebrow"><i></i> INTERACTIVE COURSE</div>
    <h1>How <em>LLMs</em><br>are made</h1>
    <p>Follow the journey from raw text to a reasoning model with hands-on experiments and visual explanations.</p>
    <div class="actions"><a class="btn primary" href="#${progress.last}">${progress.last!=='1/0'||progress.done.length?'Continue course':'Start course'} ${icon('arrow-right')}</a>
    <a class="btn" href="#models">${icon('boxes')} Explore models</a></div>
    </section>
    <section><div class="sectionHead"><h2>Training pipeline</h2><button class="text" id="builder">${icon('workflow',16)} Pipeline builder</button></div>
    <div class="pipeline">${stages.map(([c,name,desc],i)=>`<a href="#${c}/0" style="--tone:${['#b59aff','#66dacc','#ffbd76','#fc8dbb'][i]}"><small>${pad(i+1)}</small>${icon('arrow-up-right',16)}${illustration(i)}<strong>${name}</strong><span>${desc}</span></a>`).join('')}</div>
    <div id="build"></div></section>
    <div class="sectionHead"><h2>Course curriculum</h2><span>14 chapters</span></div>
    <div class="rows">${titles.slice(1).map((t,i)=>`<a href="#${i===13?'models':(i+1)+'/0'}"><span class="num">${pad(i+1)}</span>${icon(symbols[i+1])}<b>${t}</b><small>${i===13?models.length+' models':complete(i+1)?'Complete':course[i+1].lessons.length+' lessons'}</small>${icon('chevron-right')}</a>`).join('')}</div>`
  const canvas=$('canvas')
  drawWave(canvas)
  if(!matchMedia('(prefers-reduced-motion: reduce)').matches)
    $('.hero').onpointermove=e=>canvas.style.transform=`translate(${(e.clientX/innerWidth-.5)*18}px,${(e.clientY/innerHeight-.5)*12}px)`
  $('#builder').onclick=builder
}
function builder(){
  const el=$('#build')
  if(el.innerHTML){el.innerHTML='';return}
  el.innerHTML=`<article><h3>Build a training recipe</h3><p>Start with a pre-trained model. Toggle optional stages to see what data you need. This is one possible ordering. Real recipes can repeat stages.</p><div class="actions">${['SFT','DPO','RL','Distillation'].map((m,i)=>`<label><input type="checkbox" ${i===0||i===2?'checked':''}> ${m}</label>`).join('')}</div><div id="recipe"></div></article>`
  el.onchange=()=>{
    const [s,d,r,k]=[...el.querySelectorAll('input')].map(e=>e.checked)
    $('#recipe').innerHTML=`<h3>${['Base',s&&'SFT',d&&'DPO',r&&'RL',k&&'Student'].filter(Boolean).join(' → ')}</h3>
      ${s?'Use demonstrations to teach the response format. ':''}${d?'Collect ranked pairs for direct preference optimization. ':''}${r?'Sample fresh attempts and provide a verifier or reward model. ':''}${r&&!s&&!d?'Starting RL directly from a base model can make formatting and readability difficult. ':''}${k?'Train a student from teacher outputs or distributions. ':''}${!s&&!d&&!r&&!k?'The base model predicts continuations. Test whether it follows instructions before using it as an assistant.':''}`
  };el.onchange()
}
function lesson(c,n){
  const ch=course[c],l=ch.lessons[n],id=c+'/'+n
  progress.last=id;save()
  const position=methods.findIndex(m=>m.id===id)
  const next=methods[position+1]?.id||'models'
  const other=models.map((m,i)=>({...m,i})).filter(m=>m.stages.some(s=>s.status!=='Undisclosed'&&mentions({...l,id},s)))
  main.innerHTML=`<div class="eyebrow">CHAPTER ${pad(c)} / ${pad(14)}</div>
  <h1>${titles[c]}</h1><p class="lead">${ch.intro}</p>
  <div class="tabs">${ch.lessons.map((t,i)=>`<a class="${i===n?'selected':''}" href="#${c}/${i}">${progress.done.includes(c+'/'+i)?icon('check',14):i+1+'.'} ${escapeHTML(t.name)}</a>`).join('')}</div>
  <div class="sectionHead"><h2>${escapeHTML(l.name)}</h2>${bookmark(id)}</div>
  <p class="why">${l.why}</p>
  <div class="explain">${l.body}</div>
  <div id="definition" class="note" hidden aria-live="polite"></div>
  <div id="trace"></div>
  <div class="note caution">${icon('triangle-alert',17)} <div>${l.pitfall}</div></div>
  <details><summary>${icon('sigma')} Mathematics</summary><div class="equation"></div></details>
  <details><summary>${icon('code-xml')} PyTorch example</summary>
  <p>Illustrative snippet with <code>import torch</code> and <code>import torch.nn.functional as F</code>. Inputs and model components are assumed.</p>
  <pre><code>${Prism.highlight(l.code,Prism.languages.python,'python')}</code></pre></details>
  <div class="actions citations"><a class="text" href="${l.source}" target="_blank" rel="noopener">Read source ${icon('external-link',15)}</a>
  ${other.length?'<span>Related model notes</span>'+other.map(m=>`<a href="#models/${m.i}">${m.name}</a>`).join(''):''}</div>
  <article class="lab"><div class="sectionHead"><div class="eyebrow">${icon('flask-conical')} CHAPTER LAB</div><button class="text" id="reset">${icon('rotate-ccw',15)} Reset</button></div>
  <h2>${ch.lab.title}</h2><p>${ch.lab.description}</p><div id="lab"></div></article>
  <article class="quiz"><div class="eyebrow">${icon('circle-help')} KNOWLEDGE CHECK</div><h3>${l.question}</h3>
  ${l.options.map((o,i)=>`<button class="choice"><span>${'ABCD'[i]}</span> ${escapeHTML(o)}</button>`).join('')}
  <div id="feedback" aria-live="polite"></div></article>
  <div class="sectionHead"><a href="#${methods[position-1]?.id||'home'}" class="text">${icon('arrow-left')} Previous</a>
  <a class="btn primary" href="#${next}">${n+1===ch.lessons.length?'Next chapter':'Next lesson'} ${icon('arrow-right')}</a></div>`
  mountTrace(c)
  annotate($('.explain'))
  katex.render(l.math,$('.equation'),{displayMode:true,throwOnError:false})
  const reset=()=>{
    const mount=document.createElement('div')
    $('#lab').replaceChildren(mount)
    ch.lab.render(mount)
    const panel=(c===10&&n===6)||(c===7&&n>=2)||(c===8&&n===2)||(c===9&&n===4)
    if(c===9&&n===5)mount.querySelector('[data-act="2"]')?.click()
    if(panel)mount.querySelector('[data-act="1"]')?.click()
    if(c===10&&n>=1&&n<=4){
      const algorithm=mount.querySelector('[name=method]')
      algorithm.value=[0,4,1,2,3][n]
      algorithm.dispatchEvent(new Event('input',{bubbles:true}))
    }
  }
  $('#reset').onclick=reset;reset()
  function answer(i){
    const ok=i===l.answer
    document.querySelectorAll('.choice').forEach((b,j)=>b.className='choice'+(j===i?ok?' correct':' incorrect':''))
    $('#feedback').innerHTML=`<p>${ok?'Correct. '+l.feedback:'Try again. '+l.pitfall}</p>`
    if(ok&&!progress.done.includes(id)){
      progress.done.push(id);progress.last=next;save();chrome()
      const tab=$('.tabs .selected')
      tab.innerHTML=icon('check',14)+' '+escapeHTML(l.name)
    }
  }
  document.querySelectorAll('.choice').forEach((b,i)=>b.onclick=()=>answer(i))
  if(progress.done.includes(id))answer(l.answer)
}
// Model notes are cross-references. The linked release determines the evidence level.
function mentions(l,stage){
  const aliases = {
    '3/4':['latent attention'],'3/5':['mixture of experts','mixture-of-experts'],
    '3/6':['sparse attention'],'3/7':['multi-token prediction'],'3/8':['loop transformer'],
    '4/0':['pre-training'],'6/0':['continued training','continued pre-training'],
    '7/0':['sft','supervised fine-tuning'],'9/0':['rl','reinforcement learning'],
    '10/0':['grpo'],'10/2':['dr. grpo'],'11/2':['cold-start'],
    '11/3':['agent tasks','agentic rl'],'12/0':['distillation'],
    '12/1':['rejection sampling'],'12/2':['on-policy distillation','opd']
  }
  const keywords=aliases[l.id] || l.name.match(/\b[A-Z][A-Z0-9]{2,}\b/g) || [l.name]
  const haystack=(' '+stage.name+' '+stage.detail+' ').toLowerCase()
  return keywords.some(word=>{
    const term=word.toLowerCase(),i=haystack.indexOf(term)
    return i>0&&!/[a-z0-9]/.test(haystack[i-1]+haystack[i+term.length])
  })
}
function rows(list){
  return list.map(m=>`<div><a href="#${m.id}">${icon(symbols[m.c])}<b>${escapeHTML(m.name)}</b><small>${titles[m.c]}</small></a>${bookmark(m.id)}</div>`).join('')||'<p>No results. Try a different term.</p>'
}
function match(m,q){
  return [m.name,m.why,titles[m.c],m.body||'',m.c===14?models[m.id.split('/')[1]].stages.map(s=>s.detail).join(' '):''].join(' ').toLowerCase().includes(q.toLowerCase().trim())
}
function library(saved){
  main.innerHTML=`<h1>${saved?'Bookmarks':'Method library'}</h1><p>${saved?'Save a lesson or model using its bookmark icon.':'Find an explanation, experiment and worked example by topic.'}</p>
  <div class="filters"><input type="search" placeholder="Search by keyword" aria-label="Keyword"><select aria-label="Chapter"><option value="">All chapters</option>${titles.slice(1,saved?15:14).map((t,i)=>`<option value="${i+1}">${t}</option>`).join('')}</select></div><div class="rows"></div>`
  function update(){
    const c=$('select').value
    $('.rows').innerHTML=saved&&!progress.saved.length?'<p>No bookmarks yet.</p>':rows((saved?items.filter(m=>progress.saved.includes(m.id)):methods).filter(m=>(!c||m.c===+c)&&match(m,$('.filters input').value)))
  }
  $('.filters input').oninput=$('select').onchange=update;update()
}
function explorer(i){
  const options=selected=>models.map((m,j)=>`<option value="${j}" ${selected===j?'selected':''}>${m.name}</option>`).join('')
  main.innerHTML=`<div class="eyebrow">CHAPTER 14</div><h1>Model explorer</h1>
    <p>Compare published training recipes. A partial disclosure leaves details open. Undisclosed means the cited source does not establish that stage or method.</p>
    <div class="filters"><select aria-label="First model" id="first">${options(i)}</select><select id="second" aria-label="Compare with"><option value="">Compare with...</option>${options(-1)}</select></div><div class="compare"></div>
    <h2>All models</h2><input type="search" aria-label="Filter models" placeholder="Find a model or technique"><div class="rows"></div>`
  const card=j=>{
    const m=models[j]
    return `<article><div class="sectionHead"><h2>${m.name}</h2>${bookmark('models/'+j)}</div><p>${m.summary}</p>
      ${m.stages.map(s=>`<section><div class="sectionHead"><h3>${s.name}</h3><small class="${s.status}">${s.status}</small></div>${s.detail}
      <div class="actions citations"><a class="text" href="${s.source}" target="_blank" rel="noopener">Source ${icon('external-link',14)}</a>${methods.filter(l=>mentions(l,s)).map(l=>`<a href="#${l.id}">${escapeHTML(l.name)}</a>`).join('')}</div></section>`).join('')}</article>`
  }
  const update=()=>{
    const a=$('#first').value,b=$('#second').value
    history.replaceState(null,'','#models/'+a)
    $('.compare').innerHTML=card(a)+(b&&a!==b?card(b):'')
  }
  $('#first').onchange=$('#second').onchange=update;update()
  const input=$('main input')
  input.oninput=()=>$('.rows').innerHTML=rows(items.filter(m=>m.c===14&&match(m,input.value)))
  input.oninput()
}
function search(){
  const dlg=$('#searchBox')
  dlg.innerHTML=`<div class="filters"><input type="search" aria-label="Search course" placeholder="Search lessons and models..." autofocus><button class="square" aria-label="Close">${icon('x')}</button></div><div class="rows"></div>`
  const input=dlg.querySelector('input')
  dlg.querySelector('button').onclick=()=>dlg.close()
  input.oninput=()=>{
    const q=input.value.trim().toLowerCase()
    const matches=items.filter(m=>match(m,q)).sort((a,b)=>Number(b.name.toLowerCase().includes(q))-Number(a.name.toLowerCase().includes(q)))
    dlg.querySelector('.rows').innerHTML=rows(matches)
  }
  input.onkeydown=e=>{if(e.key==='Enter')dlg.querySelector('a')?.click()}
  input.oninput();dlg.showModal();input.focus()
}
function render(){
  const [p,i]=path().split('/')
  chrome()
  if(course[p]?.lessons?.[+i])lesson(+p,+i)
  else if(p==='models')explorer(models[+i]?+i:0)
  else if(p==='library'||p==='saved')library(p==='saved')
  else home()
  document.title=(nav[p]||titles[p]||'Overview')+' · '+siteName
  main.focus({preventScroll:true});scrollTo(0,0)
}
document.addEventListener('click',e=>{
  const b=e.target.closest('[data-save]')
  if(b){
    const id=b.dataset.save
    progress.saved=progress.saved.includes(id)?progress.saved.filter(x=>x!==id):[...progress.saved,id]
    save();chrome()
    document.querySelectorAll('[data-save]').forEach(a=>a.setAttribute('aria-pressed',progress.saved.includes(a.dataset.save)))
    if(path()==='saved')$('.filters input').oninput()
  }
  if(e.target.closest('a')||e.target.id==='shade'){
    document.body.classList.remove('open')
    $('#searchBox').close()
  }
})
document.addEventListener('keydown',e=>{
  if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'){e.preventDefault();search()}
  if(e.key==='Escape')document.body.classList.remove('open')
})
window.addEventListener('hashchange',render)
render()
