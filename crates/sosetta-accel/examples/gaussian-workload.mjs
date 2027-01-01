// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
// A discrete, reproducible Gaussian approximation, not the MPS algorithm.
const Q = 256;
const clamp = (v, max) => Math.min(Math.max(v, 0), max);
const channel = (v,c) => (v >>> (8*c)) & 255;

export function sampleData(w,h) {
  let state = 0x62a9b161;
  return Uint32Array.from({length:w*h},()=>{
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return state >>> 0;
  });
}

export function gaussianProfile(radius,sigma) {
  if(!Number.isInteger(radius)||radius<0||radius>32||!Number.isFinite(sigma)||sigma<=0)
    throw new Error("Gaussian requires radius 0..32 and positive finite sigma");
  const raw=Array.from({length:2*radius+1},(_,i)=>Math.exp(-0.5*((i-radius)/sigma)**2));
  const norm=raw.reduce((a,b)=>a+b,0);
  const ideal=raw.map(v=>v/norm);
  const coeff=ideal.map(v=>Math.floor(v*Q));
  // Largest remainder with symmetrical pairs, exact sum 256.
  let missing=Q-coeff.reduce((a,b)=>a+b,0);
  if(missing%2!==0){coeff[radius]++;missing--;}
  const pairs=Array.from({length:radius},(_,i)=>i).sort((i,j)=>
    (ideal[j]*Q-coeff[j])-(ideal[i]*Q-coeff[i]));
  for(let i=0;i<missing/2;++i){const k=pairs[i];coeff[k]++;coeff[2*radius-k]++;}
  if(coeff.reduce((a,b)=>a+b,0)!==Q||coeff.some((v,i)=>v!==coeff[2*radius-i]))
    throw new Error("Invalid symmetric coefficient quantization");
  const l1=ideal.reduce((a,v,i)=>a+Math.abs(v-coeff[i]/Q),0);
  const first=coeff.findIndex(v=>v!==0);
  return {radius,sigma,coeff,effectiveRadius:radius-first,scale:Q,area:Q*Q,coefficientL1Error:l1};
}
export function activeGaussian(profile) {
  const r=profile.effectiveRadius, trim=profile.radius-r;
  return {...profile,radius:r,coeff:profile.coeff.slice(trim,profile.coeff.length-trim)};
}

// Exact integer reference: one final ties-up rounding, no rounding between passes.
export function gaussianReference(src,w,h,profile) {
  const {radius:r,coeff,area}=profile;
  const tmp=new Uint32Array(w*h*4), out=new Uint32Array(w*h);
  for(let y=0;y<h;++y)for(let x=0;x<w;++x)for(let k=0;k<coeff.length;++k){
    const p=src[y*w+clamp(x+k-r,w-1)], off=(y*w+x)*4;
    for(let c=0;c<4;++c)tmp[off+c]+=channel(p,c)*coeff[k];
  }
  for(let y=0;y<h;++y)for(let x=0;x<w;++x){
    let v=0;
    for(let c=0;c<4;++c){
      let sum=0;
      for(let k=0;k<coeff.length;++k)sum+=tmp[(clamp(y+k-r,h-1)*w+x)*4+c]*coeff[k];
      v|=Math.floor((sum+area/2)/area)<<(8*c);
    }
    out[y*w+x]=v>>>0;
  }
  return out;
}

function halfIntermediate(v) {
  if(v===0)return 0;
  // Positive values are <=255. Nearest binary16, ties to even.
  const step=2**(Math.max(-14,Math.floor(Math.log2(v)))-10);
  const fraction=v/step, lower=Math.floor(fraction);
  return (fraction-lower>0.5 || (fraction-lower===0.5 && lower%2!==0)?lower+1:lower)*step;
}

// Simulate the public grouped-convolution operator graph on CPU. Vertical first
// (unlike the integer reference), every multiply/add explicitly binary32.
// Reduced-precision intermediate modes are intentionally invalid candidates.
export function gaussianGraphReference(src,w,h,profile,intermediate="fp32") {
  if(!["fp32","fp16","u8"].includes(intermediate))throw new Error("Unknown precision");
  const {radius:r,coeff,scale}=profile;
  const tmp=new Float32Array(w*h*4), out=new Uint32Array(w*h);
  const weights=coeff.map(v=>v/scale);
  for(let y=0;y<h;++y)for(let x=0;x<w;++x)for(let c=0;c<4;++c){
    let sum=0;
    for(let k=0;k<weights.length;++k)
      sum=Math.fround(sum+Math.fround(channel(src[clamp(y+k-r,h-1)*w+x],c)*weights[k]));
    tmp[(y*w+x)*4+c]=intermediate==="fp16"?halfIntermediate(sum):
      intermediate==="u8"?Math.floor(sum+0.5):sum;
  }
  for(let y=0;y<h;++y)for(let x=0;x<w;++x){
    let v=0;
    for(let c=0;c<4;++c){
      let sum=0;
      for(let k=0;k<weights.length;++k)sum=Math.fround(sum+
        Math.fround(tmp[(y*w+clamp(x+k-r,w-1))*4+c]*weights[k]));
      v|=Math.floor(Math.fround(sum+0.5))<<(8*c);
    }
    out[y*w+x]=v>>>0;
  }
  return out;
}
export function mismatches(actual,expected) {
  if(actual.length!==expected.length)throw new Error("Mismatched image length");
  let pixels=0,channels=0,maxChannelError=0,first=null;
  for(let i=0;i<expected.length;++i)if(actual[i]!==expected[i]){
    pixels++;
    for(let c=0;c<4;++c){
      const a=channel(actual[i],c),e=channel(expected[i],c);
      if(a!==e){channels++;maxChannelError=Math.max(maxChannelError,Math.abs(a-e));
        if(!first)first={pixel:i,channel:c,actual:a,expected:e};}
    }
  }
  return {pixels,channels,maxChannelError,first};
}

// Public WebNN graph. An accelerated context is a preference, not evidence of
// NPU execution. No fallback or timing result is described as hardware-NPU.
export async function runWebNNGaussian({w,h,r,sigma,n=7,batch=4}) {
  if(![w,h,n,batch].every(Number.isSafeInteger)||w<1||h<1||n<1||n>101||
     n%2!==1||batch<1||batch>32||w*h>4194304)
    throw new Error("Invalid graph dimensions, pairs or batch");
  const profile=gaussianProfile(r,sigma);
  if(!globalThis.navigator?.ml||typeof globalThis.MLGraphBuilder!=="function")
    return {status:"unavailable",reason:"Public WebNN API not exposed",profile};
  const now=()=>performance.now(), start=now();
  let context;
  try {
    context=await navigator.ml.createContext({accelerated:true,powerPreference:"high-performance"});
    const setupMs=now()-start, t=now();
    const builder=new MLGraphBuilder(context), shape=[1,h,w,4];
    const input=builder.input("rgba",{dataType:"uint8",shape});
    const asFloat=builder.cast(input,"float32");
    const active=activeGaussian(profile), er=active.radius;
    const weights=Float32Array.from({length:4*active.coeff.length},
      (_,i)=>active.coeff[i%active.coeff.length]/profile.scale);
    const k=active.coeff.length;
    const v=builder.constant({dataType:"float32",shape:[4,1,k,1]},weights);
    const hfilter=builder.constant({dataType:"float32",shape:[4,1,1,k]},weights);
    const opts={groups:4,inputLayout:"nhwc",filterLayout:"oihw"};
    const vertical=builder.conv2d(builder.pad(asFloat,[0,er,0,0],[0,er,0,0],{mode:"edge"}),v,opts);
    const horizontal=builder.conv2d(builder.pad(vertical,[0,0,er,0],[0,0,er,0],{mode:"edge"}),hfilter,opts);
    const half=builder.constant({dataType:"float32",shape:[]},new Float32Array([0.5]));
    const result=builder.cast(builder.floor(builder.add(horizontal,half)),"uint8");
    const graph=await builder.build({result}), buildMs=now()-t;
    const inTensor=await context.createTensor({dataType:"uint8",shape,writable:true});
    const outTensor=await context.createTensor({dataType:"uint8",shape,readable:true});
    const src=sampleData(w,h), expected=gaussianReference(src,w,h,profile);
    const bytes=new Uint8Array(w*h*4);
    for(let i=0;i<src.length;++i)for(let c=0;c<4;++c)bytes[i*4+c]=channel(src[i],c);
    const dispatch=()=>context.dispatch(graph,{rgba:inTensor},{result:outTensor});
    const read=async()=>{
      const b=new Uint8Array(await context.readTensor(outTensor));
      if(b.length!==bytes.length)throw new Error("Invalid WebNN output byte count");
      const out=new Uint32Array(src.length);
      for(let i=0;i<out.length;++i)out[i]=(b[4*i]|(b[4*i+1]<<8)|(b[4*i+2]<<16)|(b[4*i+3]<<24))>>>0;
      return out;
    };
    const runs=[];
    // No standard WebNN GPU/NPU timestamps or upload fence: the read wait
    // includes operation completion and result transfer. Never label as pure compute.
    for(let i=-1;i<n;++i){
      const begin=now(), beforeWrite=now();
      context.writeTensor(inTensor,bytes);
      const writeSubmitMs=now()-beforeWrite, beforeDispatch=now();
      dispatch();
      const dispatchSubmitMs=now()-beforeDispatch, beforeRead=now();
      const actual=await read(), readAwaitMs=now()-beforeRead, fullMs=now()-begin;
      const diff=mismatches(actual,expected);
      if(diff.pixels)return {status:"mismatch",profile,deviceVerified:false,diff};
      const residentStart=now();
      for(let repeat=0;repeat<batch;++repeat)dispatch();
      const residentActual=await read(), residentBatchMs=now()-residentStart;
      const residentDiff=mismatches(residentActual,expected);
      if(residentDiff.pixels)return {status:"mismatch",profile,deviceVerified:false,diff:residentDiff};
      if(i>=0)runs.push({writeSubmitMs,dispatchSubmitMs,readAwaitMs,fullMs,
        residentBatchMs,residentAmortizedMs:residentBatchMs/batch});
    }
    const summarize=k=>{
      const a=runs.map(x=>x[k]).sort((x,y)=>x-y);
      return {p50:a[Math.floor(n/2)],p95:a[Math.ceil(n*.95)-1]};
    };
    return {status:"ok",exact:true,deviceVerified:false,acceleratedHint:context.accelerated??null,
      profile,dimensions:{w,h,r,n,batch},setupMs,buildMs,
      timingScope:"WebNN host-visible wall time, not NPU timestamps",
      payloadBytes:2*bytes.byteLength,frameBudgetMs:1000/144,
      timing:Object.fromEntries(Object.keys(runs[0]).map(k=>[k,summarize(k)]))};
  } catch(e) {
    return {status:"unavailable",profile,reason:String(e),deviceVerified:false};
  } finally {context?.destroy?.();}
}
