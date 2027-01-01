// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
// Generic RGBA8 box or fixed discrete Gaussian, same semantics in both implementations.
struct Dimensions {
  width: u32,
  height: u32,
  radius: u32,
  area: u32,
}
@group(0) @binding(0) var<storage, read> pixels: array<u32>;
@group(0) @binding(1) var<storage, read_write> sums: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;
@group(0) @binding(3) var<uniform> dims: Dimensions;
@group(0) @binding(4) var<storage, read> coefficients: array<u32>;
override weighted: bool = false;
fn weight(t: u32) -> u32 {
  if (weighted) { return coefficients[t]; }
  return 1u;
}

fn index(x: i32, y: i32) -> u32 {
  return u32(clamp(y, 0, i32(dims.height) - 1)) * dims.width
       + u32(clamp(x, 0, i32(dims.width) - 1));
}
fn unpack(p: u32) -> vec4<u32> {
  return (vec4<u32>(p) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u);
}
fn pack(v: vec4<u32>) -> u32 {
  var q: vec4<u32>;
  if (weighted) {
    // The Gaussian normalization is exactly 2^16, including half-unit rounding.
    q = (v + vec4<u32>(32768u)) >> vec4<u32>(16u);
  } else {
    q = (v + vec4<u32>(dims.area / 2u)) / vec4<u32>(dims.area);
  }
  return q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);
}

@compute @workgroup_size(8, 8)
fn horizontal(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= dims.width || id.y >= dims.height) { return; }
  var sum = vec4<u32>(0u);
  let r = i32(dims.radius);
  for (var dx = -r; dx <= r; dx++) {
    sum += unpack(pixels[index(i32(id.x) + dx, i32(id.y))]) * weight(u32(dx+r));
  }
  sums[id.y * dims.width + id.x] = sum;
}
@compute @workgroup_size(8, 8)
fn vertical(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= dims.width || id.y >= dims.height) { return; }
  var sum = vec4<u32>(0u);
  let r = i32(dims.radius);
  for (var dy = -r; dy <= r; dy++) {
    sum += sums[index(i32(id.x), i32(id.y) + dy)] * weight(u32(dy+r));
  }
  result[id.y * dims.width + id.x] = pack(sum);
}

// 8x(8+2*32) RGBA32U entries = 9,216 bytes. Each group loads the
// source and clamped halo cooperatively, then reuses it across invocations.
// All invocations participate in the barrier, including partial edge groups.
var<workgroup> tile: array<vec4<u32>, 576>;
@compute @workgroup_size(8, 8)
fn horizontalTiled(@builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) lane: u32) {
  let r = dims.radius;
  let span = 8u + 2u * r;
  for (var p = lane; p < 8u * span; p += 64u) {
    let x = i32(group.x * 8u + p % span) - i32(r);
    let y = i32(group.y * 8u + p / span);
    tile[p] = unpack(pixels[index(x, y)]);
  }
  workgroupBarrier();
  if (id.x >= dims.width || id.y >= dims.height) { return; }
  var sum = vec4<u32>(0u);
  for (var t = 0u; t <= 2u * r; t++) {
    sum += tile[local.y * span + local.x + t] * weight(t);
  }
  sums[id.y * dims.width + id.x] = sum;
}
@compute @workgroup_size(8, 8)
fn verticalTiled(@builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) lane: u32) {
  let r = dims.radius;
  let span = 8u + 2u * r;
  for (var p = lane; p < 8u * span; p += 64u) {
    let x = i32(group.x * 8u + p % 8u);
    let y = i32(group.y * 8u + p / 8u) - i32(r);
    tile[p] = sums[index(x, y)];
  }
  workgroupBarrier();
  if (id.x >= dims.width || id.y >= dims.height) { return; }
  var sum = vec4<u32>(0u);
  for (var t = 0u; t <= 2u * r; t++) {
    sum += tile[(local.y + t) * 8u + local.x] * weight(t);
  }
  result[id.y * dims.width + id.x] = pack(sum);
}
