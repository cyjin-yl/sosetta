// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
import {sampleData,gaussianProfile,activeGaussian,gaussianReference,gaussianGraphReference,runWebNNGaussian} from "./gaussian-workload.mjs";
import {createCompositePass, createGlassRenderer, loadGlassShader} from "./webgpu-glass.mjs";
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
  return {p50:q(.5), p95:q(.95), p99:q(.99)};
};
export async function runProbe({w, h, r, n=7, sigma=0, chainSteps=0, rendererBoundary=false}) {
  if (![w,h,r,n,chainSteps].every(Number.isSafeInteger) || w<1 || h<1 || r<0 || r>32 ||
      n<1 || n>101 || n%2!==1 || !Number.isFinite(sigma) || sigma<0 || chainSteps<0 || chainSteps===1 || chainSteps>8) throw new Error("Invalid dimensions, 0..32 radius or odd pairs");
  if(rendererBoundary&&chainSteps)throw new Error("Select one comparison mode");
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
    const bindingFor=(source,target)=>device.createBindGroup({layout,entries:[source,intermediate,target,dimensions,coefficients].map((buffer,binding)=>({binding,resource:{buffer}}))});
    const bind=bindingFor(pixels,output);
    const alternateBind=chainSteps?bindingFor(output,pixels):null;
    device.queue.writeBuffer(dimensions,0,new Uint32Array([w,h,active?active.radius:r,profile?profile.area:(2*r+1)**2]));
    device.queue.writeBuffer(coefficients,0,coeffData);
    await device.queue.onSubmittedWorkDone();
    const src=sampleData(w,h), reference=input=>profile?gaussianReference(input,w,h,profile):rollingReference(input,w,h,r);
    const expected=reference(src);
    if(w*h<=65536) equal(expected,profile?gaussianGraphReference(src,w,h,profile):directReference(src,w,h,r));

    async function upload(data=src) {
      const t=now();
      device.queue.writeBuffer(pixels,0,data);
      await device.queue.onSubmittedWorkDone();
      return elapsed(t);
    }
    function encodeFilterPasses(enc,tiled,steps=1,measure=true) {
      const query=measure?q:null;
      // Each filter uses two passes. A separate pass orders subsequent
      // consumers; the next filter reads the previous output, not the input again.
      for(let step=0;step<steps;++step) for(let axis=0;axis<2;++axis) {
        const first=step===0&&axis===0, last=step===steps-1&&axis===1;
        const d=query&&(first||last)?{timestampWrites:{querySet:query,beginningOfPassWriteIndex:first?0:2,endOfPassWriteIndex:first?1:3}}:{};
        const pass=enc.beginComputePass(d);
        pass.setPipeline(pipeline[(tiled?2:0)+axis]);
        pass.setBindGroup(0,step%2===0?bind:alternateBind);
        pass.dispatchWorkgroups(Math.ceil(w/8),Math.ceil(h/8));
        pass.end();
      }
      if(query) {
        enc.resolveQuerySet(q,0,4,timeResolve,0);
        enc.copyBufferToBuffer(timeResolve,0,timeMap,0,32);
      }
    }
    async function resident(tiled,steps=1,measure=true) {
      const t=now(), enc=device.createCommandEncoder();
      encodeFilterPasses(enc,tiled,steps,measure);
      device.queue.submit([enc.finish()]);
      const submitMs=elapsed(t);
      const wait=now();
      await device.queue.onSubmittedWorkDone();
      return {submitMs, waitMs:elapsed(wait), residentMs:elapsed(t)};
    }
    async function read(from=output) {
      const t=now(), enc=device.createCommandEncoder();
      enc.copyBufferToBuffer(from,0,readback,0,bytes);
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
    const summarize=list=>Object.fromEntries(Object.keys(list[0]).map(k=>[k,stats(list.map(x=>x[k]))]));
    const common={
      status:"ok",adapter:adapterInfo,
      softwareOrFallback:info.isFallbackAdapter===true || /swiftshader|llvmpipe|software/i.test(info.architecture+" "+info.description),
      dimensions:{w,h,r,n},profile,
      reference:profile?"Exact fixed-weight RGBA8 discrete Gaussian, replicated edge, ties-up":"Exact RGBA8 replicated-edge box, one rounding",
      exact:true,setupMs,pipelineBuildMs,frameBudgetMs:1000/144,
      payloadBytes:2*bytes,payloadGBpsAt144:2*bytes*144/1e9,intermediatesBytes:scratch,timestampFeature:timestamp
    };
    if(rendererBoundary) {
      // A real render pass to an offscreen normalized RGBA8 attachment, but
      // intentionally no claim about the compositor's presented frames.
      const material = await loadGlassShader(device);
      const encodeComposite = await createCompositePass(device, material, {pixels, filtered: output, dimensions});
      const fused = await createGlassRenderer(device, {pixels, w, h, r, sigma, module: material});
      const target=device.createTexture({size:[w,h,1],format:"rgba8unorm",
        usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
      const targetView=target.createView();
      const pitch=Math.ceil(4*w/256)*256;
      const renderReadback=buf(pitch*h,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
      const renderedReference=new Uint32Array(w*h);
      const tint=[205,225,245],ix=Math.floor(w/4),iy=Math.floor(h/4);
      for(let y=0;y<h;++y)for(let x=0;x<w;++x){
        const i=y*w+x,inside=x>=ix&&x<w-ix&&y>=iy&&y<h-iy;
        let rgb=0;
        for(let c=0;c<3;++c){
          const v=inside?Math.floor((3*channel(expected[i],c)+tint[c]+2)/4):channel(src[i],c);
          rgb|=v<<(8*c);
        }
        renderedReference[i]=(rgb|0xff000000)>>>0;
      }
      function encodeFull(enc, view) {
        encodeFilterPasses(enc,false,1,false);
        encodeComposite(enc,view);
      }
      async function verifyRendered() {
        // Exclude this validation readback from renderer trial timings.
        const enc=device.createCommandEncoder();
        enc.copyTextureToBuffer({texture:target},{buffer:renderReadback,bytesPerRow:pitch,rowsPerImage:h},[w,h,1]);
        device.queue.submit([enc.finish()]);await renderReadback.mapAsync(GPUMapMode.READ);
        try {
          // Compare mapped rows directly, skipping WebGPU row padding.
          const raw = new DataView(renderReadback.getMappedRange());
          for (let y=0; y<h; ++y) for (let x=0; x<w; ++x) {
            const actual = raw.getUint32(y*pitch+x*4, true);
            const expected = renderedReference[y*w+x];
            if (actual !== expected) throw new Error(`RGBA8 mismatch at (${x},${y}): ${actual} != ${expected}`);
          }
        } finally {
          renderReadback.unmap();
        }
      }
      async function gpuRenderer(encode) {
        const sourceSetupMs=await upload();
        const t=now(),enc=device.createCommandEncoder();
        // Fair resident baseline: never add a CPU fence between the compute
        // pass and the render pass when the GPU can consume its own output.
        encode(enc,targetView);
        device.queue.submit([enc.finish()]);
        const submitMs=elapsed(t),wait=now();
        await device.queue.onSubmittedWorkDone();
        const queueWaitMs=elapsed(wait),fullMs=elapsed(t);
        await verifyRendered();
        return {sourceSetupMs,submitMs,queueWaitMs,fullMs};
      }
      async function hostRenderer(compute) {
        const sourceSetupMs=await upload();
        const t=now();
        const {actual,readbackMs}=await read(pixels),before=now();
        // The lower-bound path uses a prepared exact result: literally no
        // accelerator computation, conversion or device-selection overhead.
        // The other route actually computes on CPU to validate a complete
        // host hand-back proxy, not an NPU benchmark.
        const result=compute?reference(actual):expected;
        const hostComputeMs=compute?elapsed(before):null;
        const start=now();
        device.queue.writeBuffer(output,0,result);
        const handbackSubmitMs=elapsed(start),send=now(),enc=device.createCommandEncoder();
        // Queue order guarantees the returned pixels precede rendering.
        // Do not add an unnecessary upload-completion fence to this route.
        encodeComposite(enc,targetView);device.queue.submit([enc.finish()]);
        const renderSubmitMs=elapsed(send),wait=now();
        await device.queue.onSubmittedWorkDone();
        const queuedHandbackAndRenderWaitMs=elapsed(wait),fullMs=elapsed(t);
        equal(actual,src);equal(result,expected);await verifyRendered();
        return {sourceSetupMs,sourceReadbackMs:readbackMs,hostComputeMs,handbackSubmitMs,
          renderSubmitMs,queuedHandbackAndRenderWaitMs,fullMs};
      }
      const gpu=[],compact=[],lower=[],host=[];
      const routes = [
        [gpu, () => gpuRenderer(encodeFull)],
        [compact, () => gpuRenderer(fused.encode)],
        [lower, () => hostRenderer(false)],
        [host, () => hostRenderer(true)]
      ];
      try {
        for (const [, run] of routes) await run();
        for (let i=0; i<n; ++i) for (let j=0; j<routes.length; ++j) {
          const [samples, run] = routes[(i+j) % routes.length];
          samples.push(await run());
        }
      } finally {
        fused.destroy();
      }
      function rendererStats(samples) {
        const totalMs = samples.reduce((sum, sample) => sum + sample.fullMs, 0);
        return {...summarize(samples), MPixelsPerSecond: w*h*samples.length / (1000*totalMs)};
      }
      if(errors.length)throw new Error(errors.join("; "));
      return {...common,renderer:{
        exact:true,scope:"offscreen synthetic RGBA8 composition, not platform glass",
        presentation:"unmeasured",actualNpu:false,sourceSetupExcludedFromFull:true,
        gpuOnly:{...rendererStats(gpu),scratchBytes:scratch+bytes},
        fused:{...rendererStats(compact),scratchBytes:fused.scratchBytes,
          columns:fused.columns,rows:fused.rows},
        handbackLowerBound:rendererStats(lower),hostComputeProxy:rendererStats(host),
        conditionalRoomForOffloadComputeMs:stats(gpu.map((g,i)=>g.fullMs-lower[i].fullMs)),
        logicalExtraCrossingBytes:2*bytes
      }};
    }
    if(chainSteps) {
      let expectedChain=expected;
      for(let i=1;i<chainSteps;++i)expectedChain=reference(expectedChain);
      const finalBuffer=chainSteps%2?output:pixels;
      async function stagedChain() {
        const t=now();
        let data=src,uploadMs=0,residentMs=0,readbackMs=0,submitMs=0,waitMs=0;
        for(let i=0;i<chainSteps;++i) {
          uploadMs+=await upload(data);
          const part=await resident(false,1,false);
          residentMs+=part.residentMs;submitMs+=part.submitMs;waitMs+=part.waitMs;
          const r=await read();readbackMs+=r.readbackMs;data=r.actual;
        }
        const fullMs=elapsed(t);
        equal(data,expectedChain);
        return {uploadMs,residentMs,submitMs,waitMs,readbackMs,fullMs};
      }
      async function residentChain() {
        const t=now(), uploadMs=await upload();
        const timing=await resident(false,chainSteps,false);
        const {actual,readbackMs}=await read(finalBuffer);
        const fullMs=elapsed(t);
        equal(actual,expectedChain);
        return {uploadMs,...timing,readbackMs,fullMs};
      }
      await stagedChain();await residentChain();
      const staged=[],deviceOnly=[];
      for(let i=0;i<n;++i) {
        if(i%2===0){staged.push(await stagedChain());deviceOnly.push(await residentChain());}
        else{deviceOnly.push(await residentChain());staged.push(await stagedChain());}
      }
      // Separate optional timestamp sample; do not burden one wall route
      // with different query resolve/map overhead than the other.
      let residentTimestampSampleMs=null;
      if(q) {
        await upload();
        await resident(false,chainSteps,true);
        equal((await read(finalBuffer)).actual,expectedChain);
        residentTimestampSampleMs=(await times()).dispatchMs;
      }
      if(errors.length)throw new Error(errors.join("; "));
      return {...common,chain:{
        steps:chainSteps,exact:true,variant:"direct separable",scope:"dependent repeated filter, not independent frames",
        stagedLogicalPayloadBytes:bytes*2*chainSteps,residentLogicalPayloadBytes:bytes*2,
        staged:summarize(staged),resident:summarize(deviceOnly),residentTimestampSampleMs
      }};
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
    return {...common,residentCopySubmitAndFenceMs:stats(copies),baseline:summarize(baseline),tiled:summarize(tiled)};
  } finally { device.destroy(); }
}
window.runProbe=runProbe;
window.runWebNNGaussian=runWebNNGaussian;
function attach(id,fn) {
  document.getElementById(id).addEventListener("click", async () => {
    const button=document.getElementById(id), out=document.getElementById("result");
    button.disabled=true; out.textContent="Running…";
    try {out.textContent=JSON.stringify(await fn(Object.fromEntries(["w","h","r","n","sigma","chainSteps"].map(k=>[k,Number(document.getElementById(k).value)]))),null,2);}
    catch(e) {out.textContent=String(e);}
    finally {button.disabled=false;}
  });
}
attach("run",runProbe);
attach("run-webnn",runWebNNGaussian);
attach("run-renderer",args=>runProbe({...args,chainSteps:0,rendererBoundary:true}));
