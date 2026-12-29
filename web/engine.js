/* Orbit inference, dependency free. The exporter transposes projection matrices
   so each output row is contiguous. No generated answers are stored here. */
function createEngine(pack) {
  'use strict';
  const {vocab,config:c}=pack;
  const {dim:D, hidden:F, context:T, heads:H, loops:L}=c;
  const K=D/H, END=4, A=Float32Array;
  const w={};
  for(const [name,b64] of Object.entries(pack.weights)){
    const raw=atob(b64), bytes=new Uint8Array(raw.length);
    for(let i=0;i<raw.length;i++) bytes[i]=raw.charCodeAt(i);
    if(new Uint8Array(new Uint16Array([1]).buffer)[0]!==1){
      for(let i=0;i<bytes.length;i+=4) bytes.subarray(i,i+4).reverse();
    }
    w[name]=new A(bytes.buffer);
  }
  const ids=new Map(vocab.map((s,i)=>[s,i]));
  function encode(s,user=false){
    s=s.replace(/[’‘]/g,"'");
    if(user) s=s.toLowerCase().replace(/[.,!?"()\-:;]+/g,' ');
    return (s.match(/[A-Za-z]+(?:'[A-Za-z]+)*|[0-9]+(?:\.[0-9]+)?|[^\sA-Za-z0-9]/gu)||[]).map(t=>ids.get(t)??1);
  }
  function render(tokens){
    return tokens.map(t=>vocab[t]).join(' ').replace(/ +([.,?!:;)\]])/g,'$1').replace(/\b(sum|print) \(/g,'$1(').replace(/' ([A-Za-z]+) '/g,"'$1'").replace(/([(\[]) +/g,'$1');
  }
  function question(msg){
    const parts=encode(msg,true);
    return [2,...(parts.length?parts.slice(-38):[1]),3];
  }
  function prompt(q,last=null){
    const current=question(q);
    const past=last?[...question(last.q),...encode(last.a),END]:[];
    return past.length+current.length+48<=T?[...past,...current]:current;
  }

  function linear(x,matrix,size){
    const out=new A(size);
    for(let row=0, k=0;row<size;row++){
      let sum=0;
      for(let j=0;j<x.length;j++) sum+=matrix[k++]*x[j];
      out[row]=sum;
    }
    return out;
  }
  function rms(x){
    let s=0;
    for(let i=0;i<x.length;i++) s+=x[i]*x[i];
    return Math.sqrt(s/x.length+1e-5);
  }
  function norm(x,g){
    const inv=1/rms(x), y=new A(D);
    for(let i=0;i<D;i++) y[i]=x[i]*inv*g[i];
    return y;
  }
  function add(x,y,offset=0){
    for(let i=0;i<x.length;i++) x[i]+=y[offset+i];
  }
  const cos=new A(T*K/2),sin=new A(T*K/2);
  for(let t=0;t<T;t++) for(let i=0;i<K;i+=2) {
    const phase=t*Math.pow(10000,-i/K);
    cos[(t*K+i)/2]=Math.cos(phase);
    sin[(t*K+i)/2]=Math.sin(phase);
  }
  function rope(x,t){
    for(let j=0;j<2*D;j+=2){
      const k=(t*K+(j%K))/2, a=x[j], b=x[j+1];
      x[j]=a*cos[k]-b*sin[k];
      x[j+1]=a*sin[k]+b*cos[k];
    }
  }
  // A shared block processes different hidden states on different passes.
  // Its key/value cache must therefore have a separate slice for each pass.
  const keys=new A(L*T*D), values=new A(L*T*D), scores=new A(T);
  function attention(qkv,t,l){
    const base=l*T*D;
    rope(qkv,t);
    keys.set(qkv.subarray(D,2*D),base+t*D);
    values.set(qkv.subarray(2*D),base+t*D);
    const joined=new A(D);
    for(let head=0;head<H;head++){
      const start=head*K;
      let mx=-Infinity, total=0;
      for(let s=0;s<=t;s++){
        let dot=0;
        const offset=base+s*D+start;
        for(let i=0;i<K;i++) dot+=qkv[start+i]*keys[offset+i];
        scores[s]=dot/Math.sqrt(K);
        mx=Math.max(mx,scores[s]);
      }
      for(let s=0;s<=t;s++){
        scores[s]=Math.exp(scores[s]-mx);
        total+=scores[s];
      }
      for(let s=0;s<=t;s++){
        const alpha=scores[s]/total, offset=base+s*D+start;
        for(let i=0;i<K;i++) joined[start+i]+=alpha*values[offset+i];
      }
    }
    return joined;
  }
  function step(token,t,read=true){
    if(t>=T) throw new Error('The context window is full.');
    const x=w.embed.slice(token*D,(token+1)*D), strength=[];
    for(let l=0;l<L;l++){
      add(x,w.depth,l*D);
      const qkv=linear(norm(x,w.att_norm),w.qkv,3*D);
      add(x,linear(attention(qkv,t,l),w.out,D));
      const f=linear(norm(x,w.ff_norm),w.gate_up,2*F);
      for(let i=0;i<F;i++) f[i]=f[i]*f[F+i]/(1+Math.exp(-f[i]));
      add(x,linear(f.subarray(0,F),w.down,D));
      if(read) strength.push(rms(x));
    }
    if(read) return {logits:linear(norm(x,w.final_norm),w.readout,vocab.length),strength};
  }
  function predict(logits,temp,random=Math.random){
    // The displayed probabilities are raw model probabilities after role masking.
    // Temperature and top-12 truncation affect the draw, not these measurements.
    const best=[];
    for(let i=END;i<logits.length;i++){
      if(best.length===12 && logits[i]<=logits[best[11]]) continue;
      let j=0;
      while(j<best.length && logits[best[j]]>=logits[i]) j++;
      best.splice(j,0,i);
      if(best.length>12) best.pop();
    }
    const mx=logits[best[0]];
    let total=0;
    for(let i=END;i<logits.length;i++) total+=Math.exp(logits[i]-mx);
    const choices=best.slice(0,4).map(id=>({id,p:Math.exp(logits[id]-mx)/total}));
    let id=best[0];
    if(temp>0){
      const prob=best.map(i=>Math.exp((logits[i]-mx)/temp));
      let value=random()*prob.reduce((a,b)=>a+b,0);
      for(let j=0;j<prob.length;j++){
        value-=prob[j];
        if(value<=0){id=best[j];break;}
      }
    }
    return {id,choices};
  }
  function* decode(q,last,temp=0,random=Math.random){
    const input=prompt(q,last);
    let t=0, state;
    for(const id of input){
      state=step(id,t,t===input.length-1);
      t++;
    }
    const generated=[];
    for(let i=0;i<48 && t<=T;i++){
      const {id,choices}=predict(state.logits,temp,random);
      if(id!==END) generated.push(id);
      yield {id,choices,strength:state.strength,count:t,text:render(generated)};
      if(id===END || t===T || i===47) break;
      state=step(id,t++);
    }
  }
  return {vocab,c,encode,prompt,render,step,predict,decode,END};
}
