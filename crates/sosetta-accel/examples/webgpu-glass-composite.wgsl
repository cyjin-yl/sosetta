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
@group(0) @binding(3) var<storage,read> weights: array<u32>;
@group(0) @binding(4) var<storage,read_write> horizontal: array<vec2<u32>>;
fn unpack(p:u32)->vec3<u32> {
  return (vec3<u32>(p)>>vec3<u32>(0u,8u,16u)) & vec3<u32>(255u);
}
@vertex
fn vertex(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32> {
  let p=array<vec2<f32>,3>(vec2<f32>(-1.0,-1.0),vec2<f32>(3.0,-1.0),vec2<f32>(-1.0,3.0));
  return vec4<f32>(p[i],0.0,1.0);
}
fn inside(x: u32, y: u32) -> bool {
  let insetX=dims.width/4u;
  let insetY=dims.height/4u;
  return x>=insetX&&x<dims.width-insetX&&y>=insetY&&y<dims.height-insetY;
}
fn tint(rgb: vec3<u32>) -> vec3<u32> {
  return (3u*rgb+vec3<u32>(205u,225u,245u)+vec3<u32>(2u))/4u;
}
fn opaque(color: vec3<u32>) -> vec4<f32> {
  return vec4<f32>(vec3<f32>(color)/255.0,1.0);
}
@fragment
fn fragment(@builtin(position) pos:vec4<f32>)->@location(0) vec4<f32> {
  let x=u32(pos.x);
  let y=u32(pos.y);
  let i=y*dims.width+x;
  if (inside(x,y)) { return opaque(tint(unpack(filtered[i]))); }
  return opaque(unpack(original[i]));
}

// Only the center rectangle consumes blurred RGB. Horizontal taps still
// read the original image, including pixels outside that rectangle.
fn columns() -> u32 {
  return dims.width - 2u * (dims.width / 4u);
}
fn firstRow() -> u32 {
  let inset = dims.height / 4u;
  return inset - min(inset, dims.radius);
}

@compute @workgroup_size(8, 8)
fn horizontalGlass(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= columns() || id.y >= dims.height - 2u * firstRow()) { return; }
  let x = i32(id.x + dims.width / 4u);
  let row = (id.y + firstRow()) * dims.width;
  var sum = vec3<u32>(0u);
  for (var t = 0u; t <= 2u * dims.radius; t++) {
    let sx = clamp(x + i32(t) - i32(dims.radius), 0, i32(dims.width) - 1);
    sum += unpack(original[row + u32(sx)]) * weights[t];
  }
  // Max per channel = 255 * 256. Store unrounded RG and B in two words.
  horizontal[id.y * columns() + id.x] = vec2<u32>(sum.r | (sum.g << 16u), sum.b);
}

@fragment
fn verticalGlass(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let x = u32(pos.x);
  let y = u32(pos.y);
  if (!inside(x, y)) { return opaque(unpack(original[y * dims.width + x])); }
  // The compute pass's horizontal buffer is now bound read-only as filtered.
  let col = x - dims.width / 4u;
  var sum = vec3<u32>(0u);
  for (var t = 0u; t <= 2u * dims.radius; t++) {
    let sy = clamp(i32(y) + i32(t) - i32(dims.radius), 0, i32(dims.height) - 1);
    let i = 2u * ((u32(sy) - firstRow()) * columns() + col);
    let rg = filtered[i];
    sum += vec3<u32>(rg & 65535u, rg >> 16u, filtered[i + 1u]) * weights[t];
  }
  let rounded = (sum + vec3<u32>(dims.area / 2u)) / dims.area;
  return opaque(tint(rounded));
}
