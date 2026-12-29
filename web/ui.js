'use strict';
const $=id=>document.getElementById(id);
const model=createEngine(pack);
delete pack.weights;
const fmt=n=>n.toLocaleString('en-US');
const input=$('query'), lab=$('lab'), feed=$('feed'), temp=$('temp');
const models=document.querySelectorAll('.labToggle');
const narrow=matchMedia('(max-width:1040px)');
const tape=[], demo={q:'Hi', steps:[model.decode('Hi',null,0).next().value]};
let active=demo, index=0, busy=false, abort=false, session=0, opener, timer;
const icon=(id)=>'<svg class="icon" aria-hidden="true"><use href="#'+id+'"/></svg>';
const el=(tag,cls='',txt='')=>{
  const x=document.createElement(tag);
  if(cls) x.className=cls;
  x.textContent=txt;
  return x;
};
function toast(message){
  $('toast').textContent=message;
  $('toast').hidden=false;
  clearTimeout(timer);
  timer=setTimeout(()=>$('toast').hidden=true,2200);
}
function inspect(item,position=0){
  active=item;
  index=Math.max(0,Math.min(item.steps.length-1,position));
  const record=item.steps[index];
  if(!record) return;
  const name=(id)=>id===model.END?'End':model.vocab[id];
  $('source').textContent=(item===demo?'Preview for “':'Reply to “')+item.q+'”';
  $('source').title=$('source').textContent;
  $('which').textContent=(index+1)+' / '+item.steps.length;
  $('prev').disabled=index===0;
  $('nextToken').disabled=index===item.steps.length-1;
  $('chosen').textContent=name(record.id);
  $('bars').replaceChildren();
  for(const {id,p} of record.choices){
    const row=el('div','bar'+(id===record.id?' selected':''));
    const track=el('div','track'), fill=el('span','fill');
    fill.style.width=(p*100)+'%';
    track.append(fill);
    const label=el('span','name',name(id));
    label.title=label.textContent;
    row.append(label,track,el('span','prob',p<.0005?'<0.1%':(100*p).toFixed(1)+'%'));
    $('bars').append(row);
  }
  $('passes').replaceChildren();
  record.strength.forEach((r,i)=>{
    const pass=el('div','pass','Pass '+(i+1));
    pass.append(el('b','',r.toFixed(2)));
    $('passes').append(pass);
  });
  $('loopText').textContent='The same block runs '+model.c.loops+' times. These numbers show the size (RMS) of the hidden vector after each pass. This prediction used '+record.count+' of '+model.c.context+' context tokens.';
}
function openLab(show,from){
  if(show && from) opener=from;
  lab.hidden=!show;
  $('veil').hidden=!show;
  $('main').inert=show && narrow.matches;
  for(const b of models) b.setAttribute('aria-expanded',String(show));
  if(show){
    inspect(active,index);
    $('closeLab').focus({preventScroll:true});
  } else if(opener?.isConnected) opener.focus({preventScroll:true});
}
for(const btn of models) btn.onclick=()=>openLab(lab.hidden,btn);
$('closeLab').onclick=$('veil').onclick=()=>openLab(false);
narrow.addEventListener('change',()=>{$('main').inert=narrow.matches&&!lab.hidden;});
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){
    if(!lab.hidden) openLab(false);
    else if(busy) abort=true;
  }
});
$('prev').onclick=()=>inspect(active,index-1);
$('nextToken').onclick=()=>inspect(active,index+1);
$('params').textContent=fmt(pack.count);
$('heads').textContent=model.c.heads;
$('context').textContent=model.c.context;
let examplesSeen=0;
for(let run=pack.info;run;run=run.previous_run) examplesSeen+=run.examples||0;
$('facts').textContent='Trained locally from random weights on '+fmt(examplesSeen)+' chat examples, including repeats and variations. The vocabulary contains '+fmt(model.vocab.length)+' tokens. All predictions run in this tab without a server or API key.';
function temperature(){
  $('value').textContent=Number(temp.value).toFixed(2);
}
temp.oninput=temperature;
temperature();
inspect(demo);
function resize(){
  input.style.height='auto';
  input.style.height=Math.min(135,input.scrollHeight)+'px';
  const n=model.encode(input.value,true).length;
  $('limit').textContent=n>38?'Last 38 tokens':(n>20?n+' / 38':'');
  $('send').disabled=!busy&&!input.value.trim();
}
input.addEventListener('input',resize);
input.addEventListener('keydown',e=>{
  if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){
    e.preventDefault();
    if(!busy && input.value.trim()) submit(input.value.trim());
  }
});
function loading(on){
  busy=on;
  $('send').innerHTML=icon(on?'halt':'arrow');
  $('send').setAttribute('aria-label',on?'Stop generating':'Send message');
  $('thread').setAttribute('aria-busy',String(on));
  document.querySelectorAll('.retry').forEach(b=>b.disabled=on);
  resize();
}
function clear(){
  session++;
  abort=false;
  tape.length=0;
  $('main').classList.remove('active');
  $('thread').replaceChildren();
  $('welcome').hidden=$('examples').hidden=false;
  feed.hidden=true;
  input.value='';
  loading(false);
  inspect(demo);
  input.focus({preventScroll:true});
}
$('reset').onclick=clear;
function action(glyph,label,fn,show=true){
  const b=el('button','action');
  b.setAttribute('aria-label',label);
  b.title=label;
  b.innerHTML=icon(glyph);
  if(show) b.append(document.createTextNode(label));
  b.onclick=()=>fn(b);
  return b;
}
async function copyAnswer(text,node){
  try{
    await navigator.clipboard.writeText(text);
    toast('Reply copied');
  } catch {
    const selection=window.getSelection(), range=document.createRange();
    range.selectNodeContents(node);
    selection.removeAllRanges();
    selection.addRange(range);
    if(document.execCommand('copy')){
      selection.removeAllRanges();
      toast('Reply copied');
    } else toast('Text selected. Use Copy.');
  }
}
function scrollEnd(){feed.scrollTop=feed.scrollHeight;}
const wait=()=>new Promise(resolve=>setTimeout(resolve,12));
async function submit(q,retry=false){
  if(!q || busy) return;
  const ticket=++session;
  abort=false;
  if(retry){
    const old=tape.pop();
    old.node.remove();
  } else input.value='';
  const last=tape.at(-1);
  if(last) last.node.querySelector('.retry')?.remove();
  $('main').classList.add('active');
  $('welcome').hidden=$('examples').hidden=true;
  feed.hidden=false;
  loading(true);
  const node=el('article','exchange'), bot=el('div','reply');
  const avatar=el('div','avatar'), body=el('div'), answer=el('div','answer typing');
  avatar.innerHTML='<svg aria-hidden="true"><use href="#logo"/></svg>';
  body.append(answer);
  bot.append(avatar,body);
  node.append(el('div','question',q),bot);
  $('thread').append(node);
  const item={q,a:'',steps:[],node};
  tape.push(item);
  scrollEnd();
  const warnings=[];
  const parts=model.encode(q,true);
  const unk=parts.slice(-38).filter(t=>t===1).length;
  if(unk || parts.length===0) warnings.push('I couldn’t recognize '+(unk||1)+' input token'+(unk>1?'s':'')+'.');
  if(parts.length>38) warnings.push('Only the last 38 tokens were used.');
  if(last && model.prompt(q,last).length===model.prompt(q).length) warnings.push('The previous turn did not fit.');
  // Yield control to keep typing, scrolling and Stop responsive on a slow CPU.
  await wait();
  try {
    if(session!==ticket) return;
    const gen=model.decode(q,last,Number(temp.value));
    for(const step of gen){
      if(session!==ticket) return;
      if(abort) break;
      const nearBottom=feed.scrollHeight-feed.scrollTop-feed.clientHeight<86;
      item.steps.push(step);
      item.a=step.text;
      answer.textContent=item.a;
      active=item;
      index=item.steps.length-1;
      if(!lab.hidden) inspect(item,index);
      if(nearBottom) scrollEnd();
      if(step.id!==model.END) await wait();
    }
    if(abort) warnings.push('Generation stopped.');
    else if(item.steps.at(-1)?.id!==model.END) warnings.push('Reply reached the 48-token limit.');
  } catch(error) {
    console.error(error);
    warnings.push('Could not finish generation. Try a shorter message.');
  }
  if(session!==ticket) return;
  const follow=feed.scrollHeight-feed.scrollTop-feed.clientHeight<86;
  answer.classList.remove('typing');
  if(!item.a && !warnings.length) warnings.push('No reply generated. Please try again.');
  if(warnings.length) body.append(el('div','warning',warnings.join(' ')));
  const tools=el('div','answerTools');
  if(item.a) tools.append(action('copy','Copy reply',()=>copyAnswer(item.a,answer),false));
  if(item.steps.length){
    tools.append(action('graph','Inspect tokens',b=>{inspect(item);openLab(true,b);}));
    inspect(item,0);
  } else inspect(demo);
  const retryButton=action('refresh','Try again',()=>submit(q,true));
  retryButton.classList.add('retry');
  tools.append(retryButton);
  body.append(tools);
  loading(false);
  if(follow) scrollEnd();
}
$('composer').onsubmit=e=>{
  e.preventDefault();
  if(busy) abort=true;
  else submit(input.value.trim());
};
for(const b of document.querySelectorAll('[data-q]')) b.onclick=()=>submit(b.dataset.q);
resize();
