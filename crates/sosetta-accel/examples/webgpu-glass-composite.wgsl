// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
// Independent synthetic translucent backdrop + tint; not a platform material.
struct Dimensions {
  width: u32,
  height: u32,
  radius: u32,
  area: u32,
}
@group(0) @binding(0) var<storage,read> original: array<u32>;
@group(0) @binding(1) var<storage,read> filtered: array<u32>;
@group(0) @binding(2) var<uniform> dims: Dimensions;
fn unpack(p:u32)->vec3<u32> {
  return (vec3<u32>(p)>>vec3<u32>(0u,8u,16u)) & vec3<u32>(255u);
}
@vertex
fn vertex(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32> {
  let p=array<vec2<f32>,3>(vec2<f32>(-1.0,-1.0),vec2<f32>(3.0,-1.0),vec2<f32>(-1.0,3.0));
  return vec4<f32>(p[i],0.0,1.0);
}
@fragment
fn fragment(@builtin(position) pos:vec4<f32>)->@location(0) vec4<f32> {
  let x=u32(pos.x);
  let y=u32(pos.y);
  let i=y*dims.width+x;
  let insetX=dims.width/4u;
  let insetY=dims.height/4u;
  var color=unpack(original[i]);
  if(x>=insetX&&x<dims.width-insetX&&y>=insetY&&y<dims.height-insetY) {
    // Opaque test output with deterministic one-quarter pastel tint.
    color=(3u*unpack(filtered[i])+vec3<u32>(205u,225u,245u)+vec3<u32>(2u))/4u;
  }
  return vec4<f32>(vec3<f32>(color)/255.0,1.0);
}
