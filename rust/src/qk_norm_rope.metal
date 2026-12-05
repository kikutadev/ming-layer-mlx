uint gid = thread_position_in_grid.x;
    uint j = thread_position_in_threadgroup.x;      // pair index 0..63
    uint row = gid / 64;                             // row in [B, L, H]
    uint h = row % H;
    uint l = (row / H) % L;
    uint b = row / (H * L);
    float x0 = static_cast<float>(x[row * 128 + 2 * j]);
    float x1 = static_cast<float>(x[row * 128 + 2 * j + 1]);
    float ss = simd_sum(x0 * x0 + x1 * x1);
    threadgroup float part[2];
    if (thread_index_in_simdgroup == 0) { part[simdgroup_index_in_threadgroup] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = metal::rsqrt((part[0] + part[1]) / 128.0f + eps[0]);
    bfloat16_t n0 = static_cast<bfloat16_t>(x0 * r) * w[2 * j];
    bfloat16_t n1 = static_cast<bfloat16_t>(x1 * r) * w[2 * j + 1];
    float y0 = static_cast<float>(n0), y1 = static_cast<float>(n1);
    float c = cosv[l * 64 + j], s = sinv[l * 64 + j];
    uint o = ((b * H + h) * L + l) * 128 + 2 * j;
    out[o] = static_cast<bfloat16_t>(y0 * c - y1 * s);
    out[o + 1] = static_cast<bfloat16_t>(y0 * s + y1 * c);
