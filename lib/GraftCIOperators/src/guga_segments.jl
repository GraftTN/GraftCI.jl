# Shavitt walks use doubled spins. A cut through E_pq is scalar outside
# [min(p,q),max(p,q)) and carries a spinor inside. On a spinor cut we store
# the component between the two highest weights. All other components of
# this prefix follow by the Wigner–Eckart theorem.
@inline function _walk_cg(j, m, σ, J)
    abs(m) <= j || return 0.0
    σ == 0 && return Float64(J == j)
    J == j + 1 && return sqrt((j + σ*m + 2) / (2 * (j + 1)))
    J == j - 1 && return -σ * sqrt((j - σ*m) / (2 * (j + 1)))
    0.0
end

# Local segment for ket j→J, bra k→K, with occupations n and b.
# An annihilator is a dual spinor, (c_down, -c_up). The intrinsic minus
# sign of the down mode on a double uses the local order (up, down).
function _segment(j, J, k, K, n, b, opens_creation)
    min(j, J, k, K) >= 0 && 0 <= b <= 2 || return 0.0
    abs(K - k) == (b == 1) || return 0.0
    value = 0.0
    for μ in (n == 1 ? (-1:2:1) : (0:2:0)), ν in (b == 1 ? (-1:2:1) : (0:2:0))
        n == b && μ != ν && continue
        m = J - μ
        q = K - ν - m
        if k == j
            q == 0 || continue
            prefix = 1.0
        else
            abs(q) == 1 || continue
            prefix = _walk_cg(j, m, q, k) / _walk_cg(j, j, k - j, k)
            !opens_creation && q != k - j && (prefix = -prefix)
        end
        local_sign = n + b == 3 && (ν - μ) * (b - n) == -1 ? -1 : 1
        value += local_sign * prefix * _walk_cg(j, m, μ, J) * _walk_cg(k, K - ν, ν, K)
    end
    # Fermionic parity between endpoints; if the annihilator comes first
    # in orbital order its site has lost one electron before creation.
    odd = (K != J && isodd(n)) ⊻ (j == k && K != J && !opens_creation)
    odd ? -value : value
end

# Four ket steps: empty, single coupled up/down, double. The table size
# depends on the number of orbitals, not the number of CSFs or H edges.
guga_segment_bytes(norb) = 4 * 3 * 3 * 2 * sizeof(Float64) * (norb + 1)
function _segment_table(norb)
    w = zeros(Float64, 4, 3, 3, 2, norb + 1)
    for j in 0:norb, create in (false, true), d in -1:1, D in -1:1,
        (step, (n, change)) in enumerate(((0, 0), (1, 1), (1, -1), (2, 0)))
        J = j + change
        b = n + (abs(D) - abs(d)) * (create ? 1 : -1)
        w[step, d+2, D+2, create+1, j+1] = _segment(j, J, j+d, J+D, n, b, create)
    end
    w
end

@inline function _walk_factor(w, n, j, J, k, K, create)
    step = n == 1 ? (J > j ? 2 : 3) : (n == 0 ? 1 : 4)
    @inbounds w[step, k-j+2, K-J+2, create+1, j+1]
end

# E_pq, or a single fermion with its second endpoint beyond the last
# orbital. The latter leaves one open spinor index on the final cut.
@inline function _single_walk(w, occ, ket, bra, p, q)
    lo, hi = minmax(p, q)
    value = 1.0
    @inbounds for l in eachindex(occ)
        J, K = ket[l+1], bra[l+1]
        abs(K - J) == (lo <= l < hi) || return 0.0
        lo <= l <= hi || continue
        value *= _walk_factor(w, occ[l], ket[l], J, bra[l], K, p < q)
        iszero(value) && return 0.0
    end
    value
end

# One step of E_pq E_rs through an intermediate walk t→T. Summation over
# intermediate spins is local to each cut; the intermediate charge pattern
# need NOT belong to the projected charge-transfer space.
@inline function _double_step(w, n, mid, j, J, k, K, t, T, p, q, r, s)
    abs(T - t) == (mid == 1) || return 0.0
    _walk_factor(w, n, j, J, t, T, r < s) *
        _walk_factor(w, mid, t, T, k, K, p < q)
end

@inline function _double_walk(w, occ, ket, bra, p, q, r, s)
    if p == q
        return (Int(occ[p]) + (p == r) - (p == s)) * _single_walk(w, occ, ket, bra, r, s)
    elseif r == s
        return occ[r] * _single_walk(w, occ, ket, bra, p, q)
    end
    a, b = minmax(p, q)
    c, d = minmax(r, s)
    # The right generator permits either one intermediate spin (closed
    # cut), or J-1 and J+1 (open cut). The left generator screens both.
    t, u, v = 0, 1.0, 0.0
    @inbounds for l in eachindex(occ)
        j, J = ket[l], ket[l+1]
        k, K = bra[l], bra[l+1]
        n = Int(occ[l])
        mid = n + (l == r) - (l == s)
        0 <= mid <= 2 || return 0.0
        left, right = a <= l < b, c <= l < d
        T = J - right
        x = y = 0.0
        if T >= 0 && abs(K - T) == left
            iszero(u) || (x += u * _double_step(w, n, mid, j, J, k, K, t, T, p, q, r, s))
            iszero(v) || (x += v * _double_step(w, n, mid, j, J, k, K, t+2, T, p, q, r, s))
        end
        if right && abs(K - (T+2)) == left
            iszero(u) || (y += u * _double_step(w, n, mid, j, J, k, K, t, T+2, p, q, r, s))
            iszero(v) || (y += v * _double_step(w, n, mid, j, J, k, K, t+2, T+2, p, q, r, s))
        end
        iszero(x) && iszero(y) && return 0.0
        t, u, v = T, x, y
    end
    u
end
