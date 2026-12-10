/**
 * WebGPU outside the browser: Dawn's bindings for Node (the optional `webgpu` package). Resolves to the entry
 * point GpuEngine.create() takes, or throws with what to install.
 */
export async function nodeGpu() {
  let mod;
  try { mod = await import('webgpu'); } catch {
    throw new Error("the GPU engine headless needs Dawn's WebGPU for Node: npm install webgpu");
  }
  Object.assign(globalThis, mod.globals);   // GPUBufferUsage, GPUMapMode, GPUShaderStage
  return mod.create([]);
}
