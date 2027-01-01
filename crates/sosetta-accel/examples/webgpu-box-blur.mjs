// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
import {sampleData,gaussianProfile,activeGaussian,gaussianReference,gaussianGraphReference,runWebNNGaussian} from "./gaussian-workload.mjs";
const now = () => performance.now();
const elapsed = start => now() - start;
const clamp = (v, max) => Math.min(Math.max(v, 0), max);
const pack = (a, area) => {
  const half = Math.floor(area / 2);
  let out = 0;
  for (let c = 0; c < 4; ++c) out |= Math.floor((a[c] + half) / area) << (8 * c);
  return out >>> 0;
};
const channel = (v, c) => (v >>> (8 * c)) & 255;
// Independent direct separable reference for small synthetic cases, with
// unrounded intermediate. Large timing cases use a separate rolling reference.
function directReference(src, w, h, r) {
  const a = new Uint32Array(w*h*4), out = new Uint32Array(w*h);
  for (let y=0; y<h; ++y) for (let x=0; x<w; ++x) {
    for (let dx=-r; dx<=r; ++dx) {
      const p = src[y*w+clamp(x+dx,w-1)];
      for (let c=0;c<4;++c) a[(y*w+x)*4+c] += channel(p,c);
    }
  }
  for (let y=0; y<h; ++y) for (let x=0; x<w; ++x) {
    const sum = [0,0,0,0];
    for (let dy=-r; dy<=r; ++dy) for (let c=0;c<4;++c)
      sum[c] += a[(clamp(y+dy,h-1)*w+x)*4+c];
    out[y*w+x] = pack(sum,(2*r+1)**2);
  }
  return out;
}
// Horizontal first, then vertical, not the Rust kernel's vertical-first order.
function rollingReference(src, w, h, r) {
  const a = new Uint32Array(w*h*4), out = new Uint32Array(w*h);
  for (let y=0; y<h; ++y) {
    const sum = [0,0,0,0];
    for (let dx=-r; dx<=r; ++dx) {
      const p=src[y*w+clamp(dx,w-1)];
      for(let c=0;c<4;++c) sum[c]+=channel(p,c);
    }
    for(let x=0;x<w;++x) {
      const old = src[y*w+clamp(x-r,w-1)], next=src[y*w+clamp(x+r+1,w-1)];
      for(let c=0;c<4;++c) {
        a[(y*w+x)*4+c]=sum[c];
        sum[c] += channel(next,c)-channel(old,c);
      }
    }
  }
  for(let x=0;x<w;++x) {
    const sum=[0,0,0,0];
    for(let dy=-r;dy<=r;++dy) for(let c=0;c<4;++c)
      sum[c] += a[(clamp(dy,h-1)*w+x)*4+c];
    for(let y=0;y<h;++y) {
      out[y*w+x]=pack(sum,(2*r+1)**2);
      for(let c=0;c<4;++c)
        sum[c]+=a[(clamp(y+r+1,h-1)*w+x)*4+c]-a[(clamp(y-r,h-1)*w+x)*4+c];
    }
  }
  return out;
}
function equal(actual, expected) {
  if(actual.length!==expected.length) throw new Error("output length differs");
  for(let i=0;i<expected.length;++i) if(actual[i]!==expected[i])
    throw new Error("RGBA8 mismatch at pixel "+i+": "+actual[i]+" != "+expected[i]);
}
const stats = values => {
  const v=values.filter(x=>x!==null).sort((a,b)=>a-b);
  if (!v.length) return null;
  const q=p=>v[Math.ceil(p*v.length)-1];
  return {p50:q(.5), p95:q(.95)};
};
export async function runProbe({w, h, r, n=7, sigma=0}) {
  if (![w,h,r,n].every(Number.isSafeInteger) || w<1 || h<1 || r<0 || r>32 ||
      n<1 || n>101 || n%2!==1 || !Number.isFinite(sigma) || sigma<0) throw new Error("Invalid dimensions, 0..32 radius or odd pairs");
  const profile=sigma===0?null:gaussianProfile(r,sigma);
  const start = now();
  const adapter = await navigator.gpu?.requestAdapter({powerPreference:"high-performance"});
  if (!adapter) return {status:"unavailable", reason:"No WebGPU adapter"};
  const info=adapter.info;
  const adapterInfo=Object.fromEntries(["vendor","architecture","device","description","isFallbackAdapter"].map(k=>[k,info[k]]));
  const bytes=4*w*h, scratch=16*w*h;
  if (scratch>adapter.limits.maxStorageBufferBindingSize || scratch>adapter.limits.maxBufferSize ||
      Math.ceil(Math.max(w,h)/8)>adapter.limits.maxComputeWorkgroupsPerDimension)
    throw new Error("Workload exceeds adapter limits");
  const timestamp=adapter.features.has("timestamp-query");
  const device=await adapter.requestDevice({
    requiredFeatures:timestamp?["timestamp-query"]:[],
    requiredLimits:{maxStorageBufferBindingSize:scratch,maxBufferSize:scratch}
  });
  const errors=[];
  device.addEventListener("uncapturederror",e=>errors.push(e.error.message));
  const setupMs=elapsed(start);
  try {
    const pstart=now();
    const shaderResponse=await fetch("./webgpu-box-blur.wgsl");
    if(!shaderResponse.ok) throw new Error("Missing shader");
    const shader=device.createShaderModule({code:await shaderResponse.text()});
    const compileErrors=(await shader.getCompilationInfo()).messages.filter(m=>m.type==="error");
    if(compileErrors.length) throw new Error(compileErrors.map(e=>e.message).join("; "));
    const layout=device.createBindGroupLayout({entries:[
      {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},
      ...[1,2].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}})),
      {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}},
      {binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}}
    ]});
    const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[layout]});
    const entries=["horizontal","vertical","horizontalTiled","verticalTiled"];
    const pipeline=await Promise.all(entries.map(entryPoint=>device.createComputePipelineAsync({
      layout:pipelineLayout,compute:{module:shader,entryPoint,constants:{weighted:profile?1:0}}
    })));
    const pipelineBuildMs=elapsed(pstart);
    const buf=(size,usage)=>device.createBuffer({size,usage});
    const pixels=buf(bytes,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC);
    const intermediate=buf(scratch,GPUBufferUsage.STORAGE);
    const output=buf(bytes,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST);
    const dimensions=buf(16,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
    const active=profile?activeGaussian(profile):null;
    const coeffData=new Uint32Array(active?active.coeff:[1]);
    const coefficients=buf(coeffData.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);
    const readback=buf(bytes,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
    const q=timestamp?device.createQuerySet({type:"timestamp",count:4}):null;
    const timeResolve=q?buf(32,GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC):null;
    const timeMap=q?buf(32,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST):null;
    const bind=device.createBindGroup({layout,entries:[pixels,intermediate,output,dimensions,coefficients].map((buffer,binding)=>({binding,resource:{buffer}}))});
    device.queue.writeBuffer(dimensions,0,new Uint32Array([w,h,active?active.radius:r,profile?profile.area:(2*r+1)**2]));
    device.queue.writeBuffer(coefficients,0,coeffData);
    await device.queue.onSubmittedWorkDone();
    const src=sampleData(w,h), expected=profile?gaussianReference(src,w,h,profile):rollingReference(src,w,h,r);
    if(w*h<=65536) equal(expected,profile?gaussianGraphReference(src,w,h,profile):directReference(src,w,h,r));

    async function upload() {
      const t=now();
      device.queue.writeBuffer(pixels,0,src);
      await device.queue.onSubmittedWorkDone();
      return elapsed(t);
    }
    async function resident(tiled) {
      const t=now(), enc=device.createCommandEncoder();
      for(let axis=0;axis<2;++axis) {
        const d=q?{timestampWrites:{querySet:q,beginningOfPassWriteIndex:axis*2,endOfPassWriteIndex:axis*2+1}}:{};
        const pass=enc.beginComputePass(d);
        pass.setPipeline(pipeline[(tiled?2:0)+axis]);
        pass.setBindGroup(0,bind);
        pass.dispatchWorkgroups(Math.ceil(w/8),Math.ceil(h/8));
        pass.end();
      }
      if(q) {
        enc.resolveQuerySet(q,0,4,timeResolve,0);
        enc.copyBufferToBuffer(timeResolve,0,timeMap,0,32);
      }
      device.queue.submit([enc.finish()]);
      const submitMs=elapsed(t);
      const wait=now();
      await device.queue.onSubmittedWorkDone();
      return {submitMs, waitMs:elapsed(wait), residentMs:elapsed(t)};
    }
    async function read() {
      const t=now(), enc=device.createCommandEncoder();
      enc.copyBufferToBuffer(output,0,readback,0,bytes);
      device.queue.submit([enc.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const actual=new Uint32Array(readback.getMappedRange()).slice();
      readback.unmap();
      return {actual,readbackMs:elapsed(t)};
    }
    async function times() {
      if(!q) return {dispatchMs:null, horizontalMs:null, verticalMs:null};
      await timeMap.mapAsync(GPUMapMode.READ);
      const stamps=new BigUint64Array(timeMap.getMappedRange());
      const dt=(a,b)=>stamps[b]>=stamps[a]?Number(stamps[b]-stamps[a])/1e6:null;
      const timing={dispatchMs:dt(0,3), horizontalMs:dt(0,1), verticalMs:dt(2,3)};
      timeMap.unmap();
      return timing;
    }
    async function trial(tiled) {
      const t=now();
      const uploadMs=await upload();
      const residentTiming=await resident(tiled);
      const {actual,readbackMs}=await read();
      const fullMs=elapsed(t);
      equal(actual,expected);
      return {uploadMs,...residentTiming,readbackMs,fullMs,...await times()};
    }
    // Copy baseline deliberately measures a resident submit+fence,
    // not DMA bandwidth or a timestamp-measured Metal copy.
    async function residentCopy() {
      const t=now(), enc=device.createCommandEncoder();
      enc.copyBufferToBuffer(pixels,0,output,0,bytes);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      return elapsed(t);
    }
    await trial(false); await trial(true); await residentCopy();
    const baseline=[], tiled=[], copies=[];
    for(let i=0;i<n;++i) {
      if(i%2===0) {baseline.push(await trial(false)); tiled.push(await trial(true));}
      else {tiled.push(await trial(true)); baseline.push(await trial(false));}
      copies.push(await residentCopy());
    }
    if(errors.length) throw new Error(errors.join("; "));
    const summarize=list=>Object.fromEntries(Object.keys(list[0]).map(k=>[k,stats(list.map(x=>x[k]))]));
    return {
      status:"ok", adapter:adapterInfo, softwareOrFallback:info.isFallbackAdapter===true || /swiftshader|llvmpipe|software/i.test(info.architecture+" "+info.description),
      dimensions:{w,h,r,n}, profile,
      reference:profile?"Exact fixed-weight RGBA8 discrete Gaussian, replicated edge, ties-up":"Exact RGBA8 replicated-edge box, one rounding",
      exact:true, setupMs,pipelineBuildMs, frameBudgetMs:1000/144,
      payloadBytes:2*bytes,payloadGBpsAt144:2*bytes*144/1e9,
      intermediatesBytes:scratch, residentCopySubmitAndFenceMs:stats(copies),
      timestampFeature:timestamp, baseline:summarize(baseline),tiled:summarize(tiled)
    };
  } finally { device.destroy(); }
}
window.runProbe=runProbe;
window.runWebNNGaussian=runWebNNGaussian;
function attach(id,fn) {
  document.getElementById(id).addEventListener("click", async () => {
    const button=document.getElementById(id), out=document.getElementById("result");
    button.disabled=true; out.textContent="Running…";
    try {out.textContent=JSON.stringify(await fn(Object.fromEntries(["w","h","r","n","sigma"].map(k=>[k,Number(document.getElementById(k).value)]))),null,2);}
    catch(e) {out.textContent=String(e);}
    finally {button.disabled=false;}
  });
}
attach("run",runProbe);
attach("run-webnn",runWebNNGaussian);
