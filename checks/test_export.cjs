// A small, offline controller test. Use only with an Orbit export you built.
// It runs the single-file app scripts against test elements. It does not measure layout.
const assert=require("node:assert/strict");
const fs=require("node:fs");
const vm=require("node:vm");
const html=fs.readFileSync(process.argv[2] || "Orbit-Chat.html","utf8");
const scripts=Array.from(html.matchAll(/<script>([\s\S]*?)<\/script>/g),m=>m[1]);
assert.equal(scripts.length,3);
assert(!/<script[^>]* src=|<link[^>]*stylesheet/i.test(html));
assert(html.includes("connect-src 'none'"));
assert(!/fetch\(|XMLHttpRequest|sendBeacon|WebSocket/.test(scripts.join('')));
class Element {
  constructor(id){
    this.id=id; this.children=[];this.style={};this.attrs={};this.events={};
    this.dataset={};this.value='';this.textContent='';this.className='';
    this.scrollHeight=60;this.clientHeight=240;this.scrollTop=0;this.isConnected=true;
    this.classList={
      add:c=>{this.className+=' '+c;},
      remove:c=>{this.className=this.className.split(' ').filter(x=>x!==c).join(' ');}
    };
  }
  append(...nodes){for(const n of nodes){this.children.push(n);n.parent=this;}}
  replaceChildren(...nodes){this.children=[];this.append(...nodes);}
  setAttribute(k,v){this.attrs[k]=v;}
  addEventListener(k,v){this.events[k]=v;}
  remove(){this.parent.children=this.parent.children.filter(v=>v!==this);}
  querySelector(q){
    for(const child of this.children){
      if(q.startsWith('.')&&child.className.split(' ').includes(q.slice(1))) return child;
      const match=child.querySelector(q);
      if(match)return match;
    }
    return null;
  }
  focus(){}
}
const byId={};
for(const match of html.matchAll(/<[^>]+\sid="([^"]+)"[^>]*>/g)){
  const item=byId[match[1]]=new Element(match[1]);
  item.hidden=match[0].includes(' hidden');
  item.value=match[0].match(/\svalue="([^"]+)"/)?.[1]||'';
}
const buttons=Array.from(html.matchAll(/data-q="([^"]+)"/g),m=>{
  const item=new Element('suggestion'); item.dataset.q=m[1];return item;
});
const labButton=new Element('toggle');
const document={
  getElementById(id){assert(byId[id],id);return byId[id];},
  createElement:tag=>new Element(tag),
  createTextNode:s=>{const e=new Element('text');e.textContent=s;return e;},
  querySelectorAll(q){
    if(q==='[data-q]')return buttons;
    if(q==='.labToggle')return [labButton];
    if(q==='.retry')return byId.thread.children.map(n=>n.querySelector(q)).filter(Boolean);
    return [];
  },
  addEventListener(){}
};
const ctx=vm.createContext({document,console,atob,clearTimeout,setTimeout,
  matchMedia:()=>({matches:false,addEventListener(){}})});
for(const s of scripts) vm.runInContext(s,ctx);
const check=expr=>vm.runInContext(expr,ctx);
async function idle(){
  for(let i=0;i<500&&check('busy');i++) await new Promise(r=>setTimeout(r,20));
  assert(!check('busy'),'generation did not complete');
}
(async()=>{
  const ui=byId;
  ui.temp.value='0';ui.temp.oninput();
  assert.equal(ui.value.textContent,'0.00');
  assert(ui.lab.hidden);
  labButton.onclick();
  assert(!ui.lab.hidden);
  ui.closeLab.onclick();
  assert(ui.lab.hidden);
  buttons[0].onclick();
  await idle();
  assert.match(check('tape[0].a'),/looped Transformer/i);
  assert(!ui.feed.hidden);
  assert(ui.welcome.hidden);
  ui.query.value='Give me an example.';
  ui.query.events.input();
  assert(!ui.send.disabled);
  ui.query.events.keydown({key:'Enter',preventDefault(){}});
  await idle();
  assert.match(check('tape[1].a'),/three times/);
  assert.equal(ui.thread.children.length,2);
  const content=ui.thread.children[1].querySelector('.answerTools');
  const inspect=content.children.find(b=>b.title==='Inspect tokens');
  inspect.onclick();
  assert(!ui.lab.hidden);
  const atFirst=ui.which.textContent;
  ui.nextToken.onclick();
  assert.notEqual(atFirst,ui.which.textContent);
  assert.equal(ui.passes.children.length,3);
  assert.equal(ui.bars.children.length,4);
  ui.prev.onclick();
  assert.equal(atFirst,ui.which.textContent);
  ui.closeLab.onclick();
  const previous=check('tape[1].a');
  content.querySelector('.retry').onclick();
  await idle();
  assert.equal(check('tape[1].a'),previous);
  assert.equal(check('tape.length'),2);
  ui.reset.onclick();
  assert.equal(check('tape.length'),0);
  assert(!ui.welcome.hidden);
  buttons[1].onclick();
  await idle();
  assert.match(check('tape[0].a'),/^A robot on the moon /);
  ui.query.value='zxyqvg';
  ui.composer.onsubmit({preventDefault(){}});
  await idle();
  assert(ui.thread.children.at(-1).querySelector('.warning'));
  ui.query.value='Explain AI';
  ui.composer.onsubmit({preventDefault(){}});
  ui.composer.onsubmit({preventDefault(){}});
  await idle();
  assert.match(ui.thread.children.at(-1).querySelector('.warning').textContent,/stopped/);
  console.log("PASS   export, two-turn chat, inspector, retry, reset, story, unknown word and stop");
})().catch(err=>{console.error(err);process.exitCode=1;});
