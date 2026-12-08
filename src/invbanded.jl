###
# Here we implement inversion of banded matrices, beginning with Bidiagonal
###

function SemiseparableMatrix(Bi::ApplyMatrix{T,typeof(inv),<:Tuple{Bidiagonal}}) where T
    B = inv(Bi)
    n = size(B,1)
    ℓ = [1; cumprod(-B.ev./B.dv[1:end-1])]
    if B.uplo == 'L'
        SemiseparableMatrix(ApplyArray(*, inv.(B.dv) .* ℓ, inv.(ℓ)'), Zeros{T}(n,n), 0, 1)
    else
        SemiseparableMatrix(Zeros{T}(n,n), ApplyArray(*, inv.(ℓ), (inv.(B.dv) .* ℓ)'), 1, 0)
    end
end

###
# Givens-weight representation of inv(B), B upper triangular with bandwidth m:
#
#   X[i,j] = w_iᵀ S_i ⋯ S_{j-1} c_j  (i ≤ j),   [c_i S_i] = (R_{i,1} ⋯ R_{i,m})[1:m, :],
#
# where R_{i,k} is a rotation acting on coordinates (k, m+1) with cosine c[k,i]
# and sine s[k,i]. In particular c_i = c[1,i] e_1. For m = 1 this is
# X[i,j] = t_i c_j s_i ⋯ s_{j-1}.
###

struct GivensWeightMatrix{T} <: AbstractMatrix{T}
    c::Matrix{T}  # m × n cosines
    s::Matrix{T}  # m × n sines
    w::Matrix{T}  # m × n weights, w[:,i] = w_i
end

size(X::GivensWeightMatrix) = (size(X.w,2), size(X.w,2))

function getindex(X::GivensWeightMatrix{T}, i::Int, j::Int) where T
    i > j && return zero(T)
    m = size(X.w,1)
    u = [X.w[:,i]; zero(T)]
    for k = i:j-1 # [uᵀ 0] G_k = [uᵀc_k  uᵀS_k], keep uᵀS_k
        for p = 1:m
            u[p], u[m+1] = X.c[p,k]*u[p] - X.s[p,k]*u[m+1], X.s[p,k]*u[p] + X.c[p,k]*u[m+1]
        end
        u = [u[2:end]; zero(T)]
    end
    X.c[1,j] * u[1]
end

# Fill row-by-row, propagating u = w_iᵀ S_i ⋯ S_{j-1} in place across j: O(n² m) total
# with O(m) workspace, instead of O(n m) per entry via getindex.
function copyto!(dest::StridedMatrix, X::GivensWeightMatrix{T}) where T
    size(dest) == size(X) || throw(DimensionMismatch("size of destination $(size(dest)) does not match $(size(X))"))
    n = size(X,1)
    m = size(X.w,1)
    c, s, w = X.c, X.s, X.w
    u = zeros(T, m+1)
    for i = 1:n
        for p = 1:m
            u[p] = w[p,i]
        end
        u[m+1] = zero(T)
        for j = 1:i-1
            dest[i,j] = zero(T)
        end
        for j = i:n
            dest[i,j] = c[1,j] * u[1]
            j == n && break
            for p = 1:m # [uᵀ 0] G_j = [uᵀc_j  uᵀS_j]
                up, um = u[p], u[m+1]
                u[p], u[m+1] = c[p,j]*up - s[p,j]*um, s[p,j]*up + c[p,j]*um
            end
            for p = 1:m # shift: keep uᵀS_j
                u[p] = u[p+1]
            end
            u[m+1] = zero(T)
        end
    end
    dest
end

Base.Matrix{T}(X::GivensWeightMatrix) where T = copyto!(Matrix{T}(undef, size(X)...), X)
Base.Matrix(X::GivensWeightMatrix{T}) where T = Matrix{T}(X)
Base.Array(X::GivensWeightMatrix) = Matrix(X)
# needed by isapprox; the generic fallback iterates via getindex, O(n³)
LinearAlgebra.norm(X::GivensWeightMatrix, p::Real=2) = norm(Matrix(X), p)

# Broadcasting: densify any GivensWeightMatrix arguments via the fast copyto! (rather than
# entrywise getindex) and re-broadcast. This also covers A ± X for any AbstractMatrix A,
# since +/- on arrays lower to broadcast.
struct GivensWeightStyle <: Broadcast.AbstractArrayStyle{2} end
GivensWeightStyle(::Val{2}) = GivensWeightStyle()
GivensWeightStyle(::Val{N}) where N = Broadcast.DefaultArrayStyle{N}()
Broadcast.BroadcastStyle(::Type{<:GivensWeightMatrix}) = GivensWeightStyle()
Broadcast.BroadcastStyle(::GivensWeightStyle, ::Broadcast.AbstractArrayStyle{2}) = GivensWeightStyle()
Broadcast.BroadcastStyle(::GivensWeightStyle, ::Broadcast.DefaultArrayStyle{2}) = GivensWeightStyle()

_givensweight_densify(X::GivensWeightMatrix) = Matrix(X)
_givensweight_densify(x) = x
Broadcast.broadcasted(::GivensWeightStyle, f, args...) = Broadcast.broadcasted(f, map(_givensweight_densify, args)...)

# O(n m²) construction, bottom-up. T_{i+1} is the upper triangular m × m factor of the
# Gram matrix of rows i+1:i+m of inv(B ⊕ I_m) (so T_{n+1} = I), and
# M_i = [e_1/d_i | L_i T_{i+1}] with L_i the companion matrix of row i of B.
# Rotating columns (k, m+1) of M_i for k = m:-1:1 gives [T_i 0]; w_i = T_i[1,:].
function GivensWeightMatrix(Bi::ApplyMatrix{<:Any,typeof(inv),<:Tuple{BandedMatrix}})
    B = only(Bi.args)
    bandwidth(B,1) ≤ 0 || throw(ArgumentError("matrix must be upper triangular"))
    n, m = size(B,1), max(bandwidth(B,2), 1)
    T = float(eltype(B))
    c, s, w = zeros(T,m,n), zeros(T,m,n), zeros(T,m,n)
    R = Matrix{T}(I, m, m)
    for i = n:-1:1
        d = B[i,i]
        b = [i+k ≤ n ? B[i,i+k] : zero(T) for k = 1:m]
        M = [inv(d) -b'R/d; zeros(T,m-1) R[1:m-1,:]]
        for k = m:-1:1
            r = hypot(M[k,k], M[k,m+1])
            c[k,i], s[k,i] = M[k,k]/r, M[k,m+1]/r
            M[:,k], M[:,m+1] = c[k,i]*M[:,k] + s[k,i]*M[:,m+1], c[k,i]*M[:,m+1] - s[k,i]*M[:,k]
        end
        R = M[:,1:m]
        w[:,i] = R[1,:]
    end
    GivensWeightMatrix(c, s, w)
end


###
# Inverse of a general banded matrix B with bandwidths (ℓ, m), via Householder QR of B and Bᵀ:
#
#   X = B⁻¹,   X[i,j] = σ′_iᵀ F̂′_{i-m+1} ⋯ F̂′_{j-1} p′_j      (j ≥ i, state dimension m),
#              X[i,j] = p_iᵀ F̂_{i-1}ᵀ ⋯ F̂_{j-ℓ+1}ᵀ σ_j        (j < i, state dimension ℓ).
#
# Here Ĥ_k = I - τ_k ŷ_k ŷ_kᵀ is the (ℓ+1)×(ℓ+1) block of the k-th reflector of B = QR on
# rows/columns k:k+ℓ (ŷ_k is zero past row n, and Ĥ_k = I for k ≤ 0 or k ≥ n),
# F̂_k = Ĥ_k[1:ℓ, 2:ℓ+1] and σ_j = Ĥ_{j-ℓ}[2:ℓ+1, ℓ+1]. Primed quantities are the same objects
# built from Bᵀ = Q′R′ (ℓ ↔ m). The weights p_i = Γ_iᵀ w_i couple the Givens-weight
# representation R⁻¹[i,c] = w_iᵀ S_i ⋯ S_{c-1} c_c with the rows of Q through
#   Γ_k = ([c_k S_k] (1 ⊕ Γ_{k+1}) Ĥ_k)[:, 1:ℓ],   Γ_{n+1} = 0.
###

struct HouseholderWeights{T}
    Y::Matrix{T} # (ℓ+1) × n, Y[:,k] = ŷ_k
    τ::Vector{T} # n, with τ[n] = 0
    p::Matrix{T} # ℓ × n, p[:,i] = p_i
end

struct BandedInverseMatrix{T} <: AbstractMatrix{T}
    lower::HouseholderWeights{T} # from B:  strictly lower triangle
    upper::HouseholderWeights{T} # from Bᵀ: upper triangle, diagonal included
end

size(X::BandedInverseMatrix) = (size(X.lower.Y,2), size(X.lower.Y,2))

function BandedInverseMatrix(Bi::ApplyMatrix{<:Any,typeof(inv),<:Tuple{BandedMatrix}})
    B = only(Bi.args)
    T = float(eltype(B))
    ℓ, m = max(bandwidth(B,1), 1), max(bandwidth(B,2), 1) # a zero bandwidth is treated as 1
    B = BandedMatrix{T}(B, (ℓ, m))
    BandedInverseMatrix(_householder_weights(B, ℓ), _householder_weights(BandedMatrix(transpose(B)), m))
end

# QR of B by the BPS algorithm (zero semiseparable ranks), then the fused bottom-up sweep:
# (a) Givens-weight step for R⁻¹, (b) Γ_k = ([c_k S_k](1 ⊕ Γ_{k+1}) Ĥ_k)[:,1:ℓ], p_k = Γ_kᵀ w_k.
function _householder_weights(B::BandedMatrix{T}, ℓ) where T
    n = size(B,1)
    Z = zeros(T, n, 0)
    F = qr(BandedPlusSemiseparableMatrix(B, (Z,Z), (Z,Z)))
    R = F.factors.B # R in the upper part (bandwidth M = ℓ+m), Householder vectors below
    M = bandwidth(R,2)
    τ = copy(F.τ); τ[n] = zero(T)
    Y = [t == 1 ? one(T) : (k+t-1 ≤ n ? R[k+t-1,k] : zero(T)) for t = 1:ℓ+1, k = 1:n]
    Tk, Γ, p = Matrix{T}(I, M, M), zeros(T, M, ℓ), zeros(T, ℓ, n)
    κ, σ = zeros(T, M), zeros(T, M)
    for k = n:-1:1
        a = [k+q ≤ n ? R[k,k+q] : zero(T) for q = 1:M]
        Mk = [inv(R[k,k]) -a'Tk/R[k,k]; zeros(T,M-1) Tk[1:M-1,:]]
        for q = M:-1:1 # rotate columns (q, M+1) of Mk: Mk G_kᵀ = [T_k 0]
            r = hypot(Mk[q,q], Mk[q,M+1])
            κ[q], σ[q] = Mk[q,q]/r, Mk[q,M+1]/r
            Mk[:,q], Mk[:,M+1] = κ[q]*Mk[:,q] + σ[q]*Mk[:,M+1], κ[q]*Mk[:,M+1] - σ[q]*Mk[:,q]
        end
        Tk = Mk[:,1:M]
        D = [one(T) zeros(T,1,ℓ); zeros(T,M) Γ]
        D -= τ[k] * (D*Y[:,k]) * Y[:,k]' # (1 ⊕ Γ_{k+1}) Ĥ_k
        for q = M:-1:1 # D ← G_k D, applying R_{k,M} first
            D[q,:], D[M+1,:] = κ[q]*D[q,:] + σ[q]*D[M+1,:], κ[q]*D[M+1,:] - σ[q]*D[q,:]
        end
        Γ = D[1:M,1:ℓ]
        p[:,k] = Γ' * Tk[1,:]
    end
    HouseholderWeights(Y, τ, p)
end

# σ_j = Ĥ_{j-ℓ}[2:ℓ+1, ℓ+1]
function _sigma(H::HouseholderWeights{T}, j) where T
    ℓ = size(H.Y,1) - 1
    v = zeros(T, ℓ); v[ℓ] = one(T)
    k = j - ℓ
    k ≥ 1 && (v .-= H.τ[k] * H.Y[ℓ+1,k] .* H.Y[2:ℓ+1,k])
    v
end

# v ← F̂_kᵀ v = (Ĥ_k [v; 0])[2:ℓ+1], in place; a shift when Ĥ_k = I
function _apply_Fhatt!(v, H::HouseholderWeights, k)
    ℓ, n = size(H.Y,1) - 1, size(H.Y,2)
    β = 1 ≤ k ≤ n ? H.τ[k] * dot(view(H.Y,1:ℓ,k), v) : zero(eltype(v))
    for t = 1:ℓ
        v[t] = (t < ℓ ? v[t+1] : zero(eltype(v))) - (iszero(β) ? zero(β) : β * H.Y[t+1,k])
    end
    v
end

# For fixed b, call f(a, p_aᵀ F̂_{a-1}ᵀ ⋯ F̂_{b-ℓ+1}ᵀ σ_b) for a = a₀:a₁, in O(ℓ (a₁-b+ℓ)) operations.
function _sweep(f, H::HouseholderWeights, b, a₀, a₁ = size(H.Y,2))
    ℓ = size(H.Y,1) - 1
    v = _sigma(H, b)
    for k = b-ℓ+1:a₀-1
        _apply_Fhatt!(v, H, k)
    end
    for a = a₀:a₁
        f(a, dot(view(H.p,:,a), v))
        _apply_Fhatt!(v, H, a)
    end
end

function getindex(X::BandedInverseMatrix{T}, i::Int, j::Int) where T
    x = Ref(zero(T))
    j < i ? _sweep((a,y) -> x[] = y, X.lower, j, i, i) : # X[i,j] = p_iᵀ ⋯ σ_j
            _sweep((a,y) -> x[] = y, X.upper, i, j, j)   # X[i,j] = (Bᵀ)⁻¹[j,i]
    x[]
end

# Row b of the upper triangle and column b of the strictly lower triangle per sweep: O(n²(ℓ+m)).
function copyto!(dest::StridedMatrix, X::BandedInverseMatrix)
    size(dest) == size(X) || throw(DimensionMismatch("size of destination $(size(dest)) does not match $(size(X))"))
    for b = 1:size(X,1)
        _sweep((a,y) -> dest[b,a] = y, X.upper, b, b)
        _sweep((a,y) -> dest[a,b] = y, X.lower, b, b+1)
    end
    dest
end

Base.Matrix{T}(X::BandedInverseMatrix) where T = copyto!(Matrix{T}(undef, size(X)...), X)
Base.Matrix(X::BandedInverseMatrix{T}) where T = Matrix{T}(X)
Base.Array(X::BandedInverseMatrix) = Matrix(X)
LinearAlgebra.norm(X::BandedInverseMatrix, p::Real=2) = norm(Matrix(X), p)
Broadcast.BroadcastStyle(::Type{<:BandedInverseMatrix}) = GivensWeightStyle()
_givensweight_densify(X::BandedInverseMatrix) = Matrix(X)