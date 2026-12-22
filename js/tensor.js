// tensor.js -- a tiny reverse-mode autograd engine over Float32Array.
//
// This is the part that makes *training in the browser* possible without any
// library: every operation records how to push gradients backwards, and
// Tensor#backward() walks the graph in reverse topological order.
//
// Supported ops (everything the transformer in model.js needs):
//   reshape, transpose (any permutation), narrow (slice one dim),
//   add (with broadcasting), mul, mulScalar,
//   matmul (2D @ 2D and batched 3D @ 3D), softmax (last dim),
//   layerNorm (last dim), gelu (tanh approximation),
//   embedding (gather rows), crossEntropy (fused loss over the vocab dim).
//
// Tensors are dense, row-major, at most 4-D. Shapes are plain number arrays.

export class Tensor {
  constructor(data, shape, requiresGrad = false) {
    this.data = data instanceof Float32Array ? data : new Float32Array(data);
    this.shape = shape.slice();
    this.requiresGrad = requiresGrad;
    this.grad = requiresGrad ? new Float32Array(this.data.length) : null;
    this._backward = null;
    this._prev = [];
  }

  get numel() {
    return this.data.length;
  }

  /** Zero the accumulated gradient (called before each training step). */
  zeroGrad() {
    if (this.grad) this.grad.fill(0);
  }

  backward() {
    // Build topological order (post-order DFS: inputs before consumers),
    // then walk it in reverse so each node's gradient is fully accumulated
    // by its consumers before its own local backward runs.
    const topo = [];
    const visited = new Set();
    const stack = [[this, false]];
    while (stack.length) {
      const [t, expanded] = stack.pop();
      if (expanded) {
        topo.push(t);
        continue;
      }
      if (visited.has(t)) continue;
      visited.add(t);
      stack.push([t, true]);
      for (const p of t._prev) stack.push([p, false]);
    }
    topo.reverse();
    if (!this.grad) this.grad = new Float32Array(this.data.length);
    this.grad.fill(0);
    this.grad[0] = 1;
    for (const t of topo) {
      if (t._backward) t._backward();
    }
  }
}

function ensureGrad(t) {
  if (!t.grad) t.grad = new Float32Array(t.data.length);
  return t.grad;
}

function out(shape, prev, backwardFn, requiresGrad) {
  const t = new Tensor(new Float32Array(shape.reduce((a, b) => a * b, 1)), shape, requiresGrad);
  t._prev = prev;
  t._backward = backwardFn;
  return t;
}

export function numelOf(shape) {
  return shape.reduce((a, b) => a * b, 1);
}

export function zeros(shape, requiresGrad = false) {
  return new Tensor(new Float32Array(numelOf(shape)), shape, requiresGrad);
}

export function constant(data, shape) {
  const t = new Tensor(data instanceof Float32Array ? data : new Float32Array(data), shape, false);
  return t;
}

// ---------------------------------------------------------------------------
// Index helpers
// ---------------------------------------------------------------------------
// Decode a flat row-major index into coordinates, then map those coordinates
// into another tensor honouring right-aligned broadcasting. Used by the
// generic (slow but general) paths.
function broadcastIndex(flat, outShape, targetShape) {
  const coords = new Array(outShape.length);
  let rest = flat;
  for (let i = outShape.length - 1; i >= 0; i--) {
    const dim = outShape[i];
    coords[i] = rest % dim;
    rest = (rest / dim) | 0;
  }
  const offset = outShape.length - targetShape.length;
  let idx = 0;
  for (let i = 0; i < targetShape.length; i++) {
    const c = targetShape[i] === 1 ? 0 : coords[offset + i];
    idx = idx * targetShape[i] + c;
  }
  return idx;
}

function broadcastShape(a, b) {
  const n = Math.max(a.length, b.length);
  const shape = new Array(n);
  for (let i = 0; i < n; i++) {
    const da = a[a.length - 1 - i] ?? 1;
    const db = b[b.length - 1 - i] ?? 1;
    if (da !== db && da !== 1 && db !== 1) throw new Error(`add: shapes ${a} and ${b} are incompatible`);
    shape[n - 1 - i] = Math.max(da, db);
  }
  return shape;
}

// ---------------------------------------------------------------------------
// reshape / transpose / narrow
// ---------------------------------------------------------------------------
export function reshape(t, shape) {
  const resolved = shape.slice();
  const known = resolved.reduce((acc, s) => (s === -1 ? acc : acc * s), 1);
  for (let i = 0; i < resolved.length; i++) {
    if (resolved[i] === -1) resolved[i] = t.data.length / known;
  }
  if (numelOf(resolved) !== t.data.length) {
    throw new Error(`reshape: ${t.shape} (${t.data.length}) -> ${shape} (${numelOf(resolved)})`);
  }
  const result = out(resolved, [t], () => {
    if (!t.requiresGrad) return;
    const g = ensureGrad(t);
    const gd = result.grad;
    for (let i = 0; i < gd.length; i++) g[i] += gd[i];
  }, t.requiresGrad);
  result.data.set(t.data);
  return result;
}

function permuteData(data, shape, perm) {
  const newShape = perm.map((p) => shape[p]);
  const result = new Float32Array(data.length);
  const ndim = shape.length;
  const outStrides = new Array(ndim);
  let acc = 1;
  for (let i = ndim - 1; i >= 0; i--) { outStrides[i] = acc; acc *= newShape[i]; }
  const inStrides = new Array(ndim);
  acc = 1;
  for (let i = ndim - 1; i >= 0; i--) { inStrides[i] = acc; acc *= shape[i]; }
  const coords = new Array(ndim);
  for (let flat = 0; flat < data.length; flat++) {
    let rest = flat;
    for (let i = ndim - 1; i >= 0; i--) {
      const dim = newShape[i];
      coords[i] = rest % dim;
      rest = (rest / dim) | 0;
    }
    let inIdx = 0;
    for (let i = 0; i < ndim; i++) inIdx += coords[i] * inStrides[perm[i]];
    result[flat] = data[inIdx];
  }
  return { data: result, shape: newShape };
}

export function transpose(t, perm) {
  const { data, shape } = permuteData(t.data, t.shape, perm);
  const inv = new Array(perm.length);
  perm.forEach((p, i) => { inv[p] = i; });
  const result = new Tensor(data, shape, t.requiresGrad);
  result._prev = [t];
  result._backward = () => {
    if (!t.requiresGrad) return;
    const g = ensureGrad(t);
    const back = permuteData(result.grad, result.shape, inv).data;
    for (let i = 0; i < back.length; i++) g[i] += back[i];
  };
  return result;
}

export function narrow(t, dim, start, len) {
  const shape = t.shape.slice();
  shape[dim] = len;
  const result = out(shape, [t], () => {
    if (!t.requiresGrad) return;
    const g = ensureGrad(t);
    const gd = result.grad;
    for (let flat = 0; flat < gd.length; flat++) {
      let rest = flat;
      const coords = new Array(shape.length);
      for (let i = shape.length - 1; i >= 0; i--) {
        const c = shape[i];
        coords[i] = rest % c;
        rest = (rest / c) | 0;
      }
      coords[dim] += start;
      let idx = 0;
      for (let i = 0; i < t.shape.length; i++) idx = idx * t.shape[i] + coords[i];
      g[idx] += gd[flat];
    }
  }, t.requiresGrad);
  for (let flat = 0; flat < result.data.length; flat++) {
    let rest = flat;
    const coords = new Array(shape.length);
    for (let i = shape.length - 1; i >= 0; i--) {
      const c = shape[i];
      coords[i] = rest % c;
      rest = (rest / c) | 0;
    }
    coords[dim] += start;
    let idx = 0;
    for (let i = 0; i < t.shape.length; i++) idx = idx * t.shape[i] + coords[i];
    result.data[flat] = t.data[idx];
  }
  return result;
}

// ---------------------------------------------------------------------------
// Element-wise add / mul with broadcasting
// ---------------------------------------------------------------------------
export function add(a, b) {
  const shape = broadcastShape(a.shape, b.shape);
  const requiresGrad = a.requiresGrad || b.requiresGrad;
  const result = out(shape, [a, b], null, requiresGrad);
  const ad = a.data, bd = b.data, od = result.data;
  const sameShape = a.shape.length === b.shape.length && a.shape.every((s, i) => s === b.shape[i]);
  result._backward = () => {
    const gd = result.grad;
    if (!gd) return;
    if (a.requiresGrad) {
      const ga = ensureGrad(a);
      if (sameShape) { for (let i = 0; i < gd.length; i++) ga[i] += gd[i]; }
      else for (let i = 0; i < gd.length; i++) ga[broadcastIndex(i, shape, a.shape)] += gd[i];
    }
    if (b.requiresGrad) {
      const gb = ensureGrad(b);
      if (sameShape) { for (let i = 0; i < gd.length; i++) gb[i] += gd[i]; }
      else if (b.shape.length === 1 && a.shape.length === 2) {
        // bias vector over rows -- the hot path for Linear layers
        const cols = b.shape[0];
        for (let i = 0; i < gd.length; i++) gb[i % cols] += gd[i];
      } else for (let i = 0; i < gd.length; i++) gb[broadcastIndex(i, shape, b.shape)] += gd[i];
    }
  };
  if (sameShape) {
    for (let i = 0; i < od.length; i++) od[i] = ad[i] + bd[i];
  } else if (b.shape.length === 1 && a.shape.length === 2 && b.shape[0] === a.shape[1]) {
    const cols = b.shape[0];
    for (let i = 0; i < od.length; i++) od[i] = ad[i] + bd[i % cols];
  } else if (a.shape.length === 3 && b.shape.length === 2 && a.shape[1] === b.shape[0] && a.shape[2] === b.shape[1]) {
    const per = b.shape[0] * b.shape[1];
    for (let i = 0; i < od.length; i++) od[i] = ad[i] + bd[i % per];
  } else {
    for (let i = 0; i < od.length; i++) {
      od[i] = ad[broadcastIndex(i, shape, a.shape)] + bd[broadcastIndex(i, shape, b.shape)];
    }
  }
  return result;
}

export function mul(a, b) {
  const shape = broadcastShape(a.shape, b.shape);
  const requiresGrad = a.requiresGrad || b.requiresGrad;
  const result = out(shape, [a, b], null, requiresGrad);
  const ad = a.data, bd = b.data, od = result.data;
  const sameShape = a.shape.length === b.shape.length && a.shape.every((s, i) => s === b.shape[i]);
  for (let i = 0; i < od.length; i++) {
    const ia = sameShape ? i : broadcastIndex(i, shape, a.shape);
    const ib = sameShape ? i : broadcastIndex(i, shape, b.shape);
    od[i] = ad[ia] * bd[ib];
  }
  result._backward = () => {
    const gd = result.grad;
    if (!gd) return;
    if (a.requiresGrad) {
      const ga = ensureGrad(a);
      for (let i = 0; i < gd.length; i++) {
        const ia = sameShape ? i : broadcastIndex(i, shape, a.shape);
        const ib = sameShape ? i : broadcastIndex(i, shape, b.shape);
        ga[ia] += gd[i] * bd[ib];
      }
    }
    if (b.requiresGrad) {
      const gb = ensureGrad(b);
      for (let i = 0; i < gd.length; i++) {
        const ia = sameShape ? i : broadcastIndex(i, shape, a.shape);
        const ib = sameShape ? i : broadcastIndex(i, shape, b.shape);
        gb[ib] += gd[i] * ad[ia];
      }
    }
  };
  return result;
}

export function mulScalar(t, s) {
  const result = out(t.shape.slice(), [t], () => {
    if (!t.requiresGrad) return;
    const g = ensureGrad(t);
    const gd = result.grad;
    for (let i = 0; i < gd.length; i++) g[i] += gd[i] * s;
  }, t.requiresGrad);
  const od = result.data, td = t.data;
  for (let i = 0; i < od.length; i++) od[i] = td[i] * s;
  return result;
}

// ---------------------------------------------------------------------------
// matmul -- 2D@2D and batched 3D@3D (single batch dim, same on both sides)
// ---------------------------------------------------------------------------
function matmul2dFwd(ad, aOff, m, k, bd, bOff, n, od, oOff) {
  for (let i = 0; i < m; i++) {
    const oRow = oOff + i * n;
    const aRow = aOff + i * k;
    for (let kk = 0; kk < k; kk++) {
      const aik = ad[aRow + kk];
      const bRow = bOff + kk * n;
      for (let j = 0; j < n; j++) od[oRow + j] += aik * bd[bRow + j];
    }
  }
}

export function matmul(a, b) {
  let batch = 1, m, k, n;
  let aShape = a.shape, bShape = b.shape;
  if (a.shape.length === 2 && b.shape.length === 2) {
    [m, k] = a.shape; [, n] = b.shape;
  } else if (a.shape.length === 3 && b.shape.length === 3) {
    batch = a.shape[0]; m = a.shape[1]; k = a.shape[2]; n = b.shape[2];
    if (b.shape[0] !== batch || b.shape[1] !== k) throw new Error(`matmul: ${a.shape} @ ${b.shape}`);
  } else {
    throw new Error(`matmul: unsupported shapes ${a.shape} @ ${b.shape}`);
  }
  const outShape = a.shape.length === 3 ? [batch, m, n] : [m, n];
  const requiresGrad = a.requiresGrad || b.requiresGrad;
  const result = out(outShape, [a, b], null, requiresGrad);
  for (let bt = 0; bt < batch; bt++) {
    matmul2dFwd(a.data, bt * m * k, m, k, b.data, bt * k * n, n, result.data, bt * m * n);
  }
  result._backward = () => {
    const gd = result.grad;
    if (!gd) return;
    if (a.requiresGrad) {
      const ga = ensureGrad(a);
      // gradA = gradOut @ B^T   (per batch)
      for (let bt = 0; bt < batch; bt++) {
        const gOff = bt * m * n, bOff = bt * k * n, aOff = bt * m * k;
        for (let i = 0; i < m; i++) {
          for (let kk = 0; kk < k; kk++) {
            let s = 0;
            const gRow = gOff + i * n, bRow = bOff + kk * n;
            for (let j = 0; j < n; j++) s += gd[gRow + j] * b.data[bRow + j];
            ga[aOff + i * k + kk] += s;
          }
        }
      }
    }
    if (b.requiresGrad) {
      const gb = ensureGrad(b);
      // gradB = A^T @ gradOut   (per batch)
      for (let bt = 0; bt < batch; bt++) {
        const gOff = bt * m * n, bOff = bt * k * n, aOff = bt * m * k;
        for (let i = 0; i < m; i++) {
          const aRow = aOff + i * k, gRow = gOff + i * n;
          for (let kk = 0; kk < k; kk++) {
            const aik = a.data[aRow + kk];
            const bRow = bOff + kk * n;
            for (let j = 0; j < n; j++) gb[bRow + j] += aik * gd[gRow + j];
          }
        }
      }
    }
  };
  return result;
}

// ---------------------------------------------------------------------------
// softmax / layerNorm / gelu over the last dimension
// ---------------------------------------------------------------------------
export function softmax(t) {
  const d = t.shape[t.shape.length - 1];
  const rows = t.data.length / d;
  const result = out(t.shape.slice(), [t], () => {
    if (!t.requiresGrad) return;
    const g = ensureGrad(t);
    const gd = result.grad, yd = result.data;
    for (let r = 0; r < rows; r++) {
      const off = r * d;
      let dot = 0;
      for (let j = 0; j < d; j++) dot += gd[off + j] * yd[off + j];
      for (let j = 0; j < d; j++) g[off + j] += yd[off + j] * (gd[off + j] - dot);
    }
  }, t.requiresGrad);
  const td = t.data, od = result.data;
  for (let r = 0; r < rows; r++) {
    const off = r * d;
    let max = -Infinity;
    for (let j = 0; j < d; j++) if (td[off + j] > max) max = td[off + j];
    let sum = 0;
    for (let j = 0; j < d; j++) { const e = Math.exp(td[off + j] - max); od[off + j] = e; sum += e; }
    const inv = 1 / sum;
    for (let j = 0; j < d; j++) od[off + j] *= inv;
  }
  return result;
}

export function layerNorm(t, w, b, eps = 1e-5) {
  const d = t.shape[t.shape.length - 1];
  const rows = t.data.length / d;
  const xhat = new Float32Array(t.data.length);
  const invStd = new Float32Array(rows);
  const result = out(t.shape.slice(), [t, w, b], null, t.requiresGrad || w.requiresGrad || b.requiresGrad);
  const td = t.data, wd = w.data, bd = b.data, od = result.data;
  for (let r = 0; r < rows; r++) {
    const off = r * d;
    let mean = 0;
    for (let j = 0; j < d; j++) mean += td[off + j];
    mean /= d;
    let varSum = 0;
    for (let j = 0; j < d; j++) { const diff = td[off + j] - mean; varSum += diff * diff; }
    const inv = 1 / Math.sqrt(varSum / d + eps);
    invStd[r] = inv;
    for (let j = 0; j < d; j++) {
      const xh = (td[off + j] - mean) * inv;
      xhat[off + j] = xh;
      od[off + j] = xh * wd[j] + bd[j];
    }
  }
  result._backward = () => {
    const gd = result.grad;
    if (!gd) return;
    if (w.requiresGrad) {
      const gw = ensureGrad(w);
      for (let r = 0; r < rows; r++) {
        const off = r * d;
        for (let j = 0; j < d; j++) gw[j] += gd[off + j] * xhat[off + j];
      }
    }
    if (b.requiresGrad) {
      const gb = ensureGrad(b);
      for (let r = 0; r < rows; r++) {
        const off = r * d;
        for (let j = 0; j < d; j++) gb[j] += gd[off + j];
      }
    }
    if (t.requiresGrad) {
      const g = ensureGrad(t);
      for (let r = 0; r < rows; r++) {
        const off = r * d;
        let sum1 = 0, sum2 = 0;
        for (let j = 0; j < d; j++) {
          const dxh = gd[off + j] * wd[j];
          sum1 += dxh;
          sum2 += dxh * xhat[off + j];
        }
        const inv = invStd[r];
        for (let j = 0; j < d; j++) {
          const dxh = gd[off + j] * wd[j];
          g[off + j] += inv * (dxh - sum1 / d - xhat[off + j] * (sum2 / d));
        }
      }
    }
  };
  return result;
}

const GELU_C = Math.sqrt(2 / Math.PI); // 0.7978845608028654

export function gelu(t) {
  const result = out(t.shape.slice(), [t], () => {
    if (!t.requiresGrad) return;
    const g = ensureGrad(t);
    const gd = result.grad, td = t.data;
    for (let i = 0; i < td.length; i++) {
      const x = td[i];
      const inner = GELU_C * (x + 0.044715 * x * x * x);
      const th = Math.tanh(inner);
      const deriv = 0.5 * (1 + th + x * (1 - th * th) * GELU_C * (1 + 0.134145 * x * x));
      g[i] += gd[i] * deriv;
    }
  }, t.requiresGrad);
  const td = t.data, od = result.data;
  for (let i = 0; i < td.length; i++) {
    const x = td[i];
    od[i] = 0.5 * x * (1 + Math.tanh(GELU_C * (x + 0.044715 * x * x * x)));
  }
  return result;
}

// ---------------------------------------------------------------------------
// embedding lookup + fused cross-entropy
// ---------------------------------------------------------------------------
export function embedding(weight, indices) {
  // weight: [vocab, d], indices: Int32Array of length N -> [N, d]
  const d = weight.shape[1];
  const count = indices.length;
  const result = out([count, d], [weight], () => {
    if (!weight.requiresGrad) return;
    const gw = ensureGrad(weight);
    const gd = result.grad;
    for (let i = 0; i < count; i++) {
      const row = indices[i] * d, off = i * d;
      for (let j = 0; j < d; j++) gw[row + j] += gd[off + j];
    }
  }, weight.requiresGrad);
  const wd = weight.data, od = result.data;
  for (let i = 0; i < count; i++) {
    const row = indices[i] * d, off = i * d;
    for (let j = 0; j < d; j++) od[off + j] = wd[row + j];
  }
  return result;
}

export function crossEntropy(logits, targets) {
  // logits: [N, V], targets: Int32Array(N). Returns mean loss as shape [1].
  const [count, vocab] = logits.shape;
  const probs = new Float32Array(logits.data.length);
  const ld = logits.data;
  let loss = 0;
  for (let i = 0; i < count; i++) {
    const off = i * vocab;
    let max = -Infinity;
    for (let j = 0; j < vocab; j++) if (ld[off + j] > max) max = ld[off + j];
    let sum = 0;
    for (let j = 0; j < vocab; j++) { const e = Math.exp(ld[off + j] - max); probs[off + j] = e; sum += e; }
    const inv = 1 / sum;
    for (let j = 0; j < vocab; j++) probs[off + j] *= inv;
    loss -= Math.log(Math.max(probs[off + targets[i]], 1e-12));
  }
  loss /= count;
  const result = out([1], [logits], () => {
    if (!logits.requiresGrad) return;
    const g = ensureGrad(logits);
    const gd = g;
    for (let i = 0; i < count; i++) {
      const off = i * vocab, tgt = targets[i];
      for (let j = 0; j < vocab; j++) gd[off + j] += probs[off + j] / count;
      gd[off + tgt] -= 1 / count;
    }
  }, logits.requiresGrad);
  result.data[0] = loss;
  return result;
}
