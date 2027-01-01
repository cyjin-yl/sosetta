// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
import test from "node:test";
import assert from "node:assert/strict";
import {gaussianProfile,activeGaussian,gaussianReference,gaussianGraphReference,sampleData,mismatches,runWebNNGaussian} from "./gaussian-workload.mjs";

test("all admitted radii retain nonnegative symmetric coefficients and exact DC gain",()=>{
  for(let r=0;r<=32;++r)for(const sigma of [Number.MIN_VALUE,0.05,0.5,1.8,3,10,1e9]){
    const p=gaussianProfile(r,sigma);
    assert.equal(p.coeff.length,2*r+1);
    assert.equal(p.coeff.reduce((a,b)=>a+b,0),256);
    assert.ok(p.coeff.every(v=>Number.isInteger(v)&&v>=0));
    assert.deepEqual(p.coeff,p.coeff.slice().reverse());
    assert.ok(Number.isFinite(p.coefficientL1Error));
    const a=activeGaussian(p);
    assert.ok(a.radius<=r);
    assert.ok(a.coeff[0]>0&&a.coeff.at(-1)>0);
    assert.equal(a.coeff.reduce((x,y)=>x+y,0),256);
  }
  for(const [r,s] of [[-1,1],[33,1],[1,0],[1,Infinity],[1,NaN]])assert.throws(()=>gaussianProfile(r,s));
});

test("opposite-axis exact binary32 graph matches integer reference including ties and edges",()=>{
  for(const [w,h,r,sigma] of [[1,1,0,1],[1,7,32,3],[13,1,4,1],[11,13,12,3],[32,25,6,1.8],[7,9,32,1e9]]){
    const profile=gaussianProfile(r,sigma),src=sampleData(w,h);
    const ref=gaussianReference(src,w,h,profile);
    assert.deepEqual(gaussianGraphReference(src,w,h,profile),ref);
    assert.deepEqual(gaussianReference(src,w,h,activeGaussian(profile)),ref);
    assert.deepEqual(gaussianGraphReference(src,w,h,activeGaussian(profile)),ref);
    const constant=new Uint32Array(w*h).fill(0xFF7F005B);
    assert.deepEqual(gaussianReference(constant,w,h,profile),constant);
    assert.deepEqual(gaussianGraphReference(constant,w,h,profile),constant);
    if(r===0)assert.deepEqual(ref,src);
  }
  // 1x2: exactly half of one LSB in a weighted average is rounded upward.
  const profile={radius:1,coeff:[64,128,64],scale:256,area:65536};
  const pixels=new Uint32Array([0,2]);
  assert.deepEqual(gaussianReference(pixels,1,2,profile),new Uint32Array([1,2]));
  assert.deepEqual(gaussianGraphReference(pixels,1,2,profile),new Uint32Array([1,2]));
});

test("narrowing between the passes is not an equal-quality Gaussian",()=>{
  const src=sampleData(11,13),profile=gaussianProfile(12,3);
  const expected=gaussianReference(src,11,13,profile);
  const fp16=mismatches(gaussianGraphReference(src,11,13,profile,"fp16"),expected);
  const u8=mismatches(gaussianGraphReference(src,11,13,profile,"u8"),expected);
  assert.deepEqual(fp16,{pixels:4,channels:4,maxChannelError:1,first:{pixel:11,channel:1,actual:156,expected:157}});
  assert.deepEqual(u8,{pixels:46,channels:55,maxChannelError:1,first:{pixel:7,channel:1,actual:144,expected:145}});
});

test("missing WebNN API is explicit, not a successful NPU result",async()=>{
  if(globalThis.navigator?.ml)return;
  const r=await runWebNNGaussian({w:3,h:4,r:1,sigma:1,n:1});
  assert.equal(r.status,"unavailable");
  assert.ok(!r.exact);
});
