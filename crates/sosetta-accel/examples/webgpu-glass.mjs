// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2027 Chenye Jin and UniXNU / Sosetta contributors
import {activeGaussian, gaussianProfile} from "./gaussian-workload.mjs";

export async function loadGlassShader(device) {
  const response = await fetch(new URL("./webgpu-glass-composite.wgsl", import.meta.url));
  if (!response.ok) throw new Error("Missing composite shader");
  const module = device.createShaderModule({code: await response.text()});
  const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === "error");
  if (errors.length) throw new Error(errors.map(e => e.message).join("; "));
  return module;
}

// Both renderers use the same target, triangle, opaque background and tint.
export async function createCompositePass(device, module, {pixels, filtered, dimensions, weights}) {
  const pipeline = await device.createRenderPipelineAsync({
    layout: "auto",
    vertex: {module, entryPoint: "vertex"},
    fragment: {
      module, entryPoint: weights ? "verticalGlass" : "fragment",
      targets: [{format: "rgba8unorm"}]
    }
  });
  const buffers = [pixels, filtered, dimensions];
  if (weights) buffers.push(weights);
  const group = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: buffers.map((buffer, binding) => ({binding, resource: {buffer}}))
  });
  return (encoder, view) => {
    const pass = encoder.beginRenderPass({colorAttachments: [{
      view, loadOp: "clear", clearValue: {r: 0, g: 0, b: 0, a: 1}, storeOp: "store"
    }]});
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.draw(3);
    pass.end();
  };
}

// Keep the input GPUBuffer and output texture under caller ownership. Reuse
// the pipelines, bindings and compact sums across frames on the same queue.
export async function createGlassRenderer(device, {pixels, w, h, r, sigma = 0, module}) {
  const limits = device.limits;
  if (![w, h, r].every(Number.isSafeInteger) || Math.min(w, h) < 1 ||
      Math.max(w, h) > limits.maxTextureDimension2D || r < 0 || r > 32 ||
      !Number.isFinite(sigma) || sigma < 0) {
    throw new RangeError("Invalid glass dimensions, radius or sigma");
  }
  if (!(pixels.usage & GPUBufferUsage.STORAGE) || pixels.size < w * h * 4 ||
      pixels.size > limits.maxStorageBufferBindingSize) {
    throw new RangeError("Expected a bindable RGBA8 storage buffer");
  }
  const active = sigma ? activeGaussian(gaussianProfile(r, sigma)) : null;
  const radius = active ? active.radius : r;
  const columns = w - 2 * Math.floor(w / 4);
  const rows = h - 2 * Math.max(0, Math.floor(h / 4) - radius);
  const scratchBytes = columns * rows * 8;
  if (scratchBytes > Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize)) {
    throw new RangeError("Glass sums exceed device limits");
  }
  const shader = module ?? await loadGlassShader(device);
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto", compute: {module: shader, entryPoint: "horizontalGlass"}
  });
  const owned = [];
  function allocate(size, usage, data) {
    const buffer = device.createBuffer({size, usage, mappedAtCreation: !!data});
    owned.push(buffer);
    if (data) {
      new Uint32Array(buffer.getMappedRange()).set(data);
      buffer.unmap();
    }
    return buffer;
  }
  function destroy() {
    for (const buffer of owned) buffer.destroy();
  }
  try {
    const coeff = active ? active.coeff : Array(2 * r + 1).fill(1);
    const area = active ? active.area : (2 * r + 1) ** 2;
    const dimensions = allocate(16, GPUBufferUsage.UNIFORM, [w, h, radius, area]);
    const weights = allocate(4 * coeff.length, GPUBufferUsage.STORAGE, coeff);
    const sums = allocate(scratchBytes, GPUBufferUsage.STORAGE);
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: pixels}},
        {binding: 2, resource: {buffer: dimensions}},
        {binding: 3, resource: {buffer: weights}},
        {binding: 4, resource: {buffer: sums}}
      ]
    });
    const draw = await createCompositePass(device, shader, {pixels, filtered: sums, dimensions, weights});
    function encode(encoder, view) {
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(columns / 8), Math.ceil(rows / 8));
      pass.end();
      draw(encoder, view);
    }
    return {encode, destroy, scratchBytes, columns, rows};
  } catch (error) {
    destroy();
    throw error;
  }
}
