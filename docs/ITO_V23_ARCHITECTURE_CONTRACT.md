# Hợp đồng kiến trúc ITO-Net v2.3

Nguồn là [PDF thiết kế 18 trang](Bản_thiết_kế_hệ_thống_Project_III.pdf), SHA-256 `42399f8eeb3bef507266efe66b8ea9c9230a9bafac62e93283536cc18a1b3b24`. Hình 1 đặt Evidence bên cạnh Relation Encoder, chia sẻ G giữa hai ridge và dùng trọng số chung cho hai tập, mỗi tập sinh memory riêng. Các shape dưới đây giữ đúng hướng nguồn → đích, với `r_ij=s_j−s_i`. Tổng thiết kế **2.414.536** tham số, gồm **944.256** cho ba module relation/memory/personal. ArcFace ngoại tuyến có 0 tham số trainable trong repo.

## Khối A và phép giải dùng chung (tr. 4–5, 8–9)

| Hạng mục | Contract và công thức | Tham số |
|---|---|---:|
| State Adapter | Embedding L2 FP32 `[...,512]` → Linear 512→256 bias 0, W trực giao theo hàng → LayerNorm affine → `s[...,256]`. | 131.840 |
| Population Dictionary | `G=V+P C(s)`, V `[256,32]` init trực chuẩn, P `[256,64]`, C từ Linear 256→512, GELU, Linear 512→2048 init zero, reshape `[...,64,32]`. `R_G=mean_s ‖GᵀG−I₃₂‖²_F/32`. | 1.206.784 |
| Population Operator | Linear 256→256, GELU, Linear 256→256 rồi reshape `ζ[...,32,8]` và L2-normalize theo cột. `U₀=Gζ`. | 131.584 |
| Ridge Solver | `B=GᵀG+0,05 I₃₂`, `b=Gᵀr`, `W=ZᵀBZ+0,05 I₈`, `v=Zᵀb`. Cholesky giải `Wδ=v`, `c_Z=‖r‖²−vᵀδ`. Dùng `Z=ζ` cho population. Giải `Bκ=b` cho relation. FP32, thử jitter 10⁻⁶ có log nếu lỗi, báo lỗi nếu vẫn thất bại. | 0 |
| Population Head | `ρ̂₀=(c_ζ+ε₂ρ̄)/(‖r‖²+ε₂)`, `x_ab=(ρ̂₀(a→b)+ρ̂₀(b→a))/2`, `d_ab=u_a u_b ω(r_ab)`. `E₀=−τ log[(Σ d exp(−x/τ)+ε₀ exp(−ρ̄/τ))/(Σd+ε₀)]`. `score₀=−w₁E₀+b₀+MLP(log(ñ_A ñ_B), abs(log ñ_A−log ñ_B))`. MLP 2→16→1 với GELU, lớp cuối zero; τ init 0,1, giới hạn [0,02;0,5]; softplus w₁ init 8; b₀ đề xuất init +w₁ EMA(E₀). | 68 |
| Population Loss | `L_A=mean_same(ρ̂₀)+BCEWithLogits(score₀,y)+0,1 R`. R gồm VICReg variance/covariance, R_G, chuẩn cột ζ và `max(0,0,1−E_same‖r‖²/E_diff‖r‖²)` với sàn dương cho mẫu số. | 0 |

Kiểm thử ridge so nghiệm least squares và FP64, giá trị trong [0,‖r‖²] tới sai số số học, jitter và gradient. Kiểm G=V lúc init, chuẩn cột ζ, soft-min ổn định bằng logsumexp và E₀=ρ̄ khi mọi d=0.

## Evidence và khối B (tr. 5–9)

| Hạng mục | Contract và công thức | Tham số |
|---|---|---:|
| Effective Evidence | Mask padding, `A_ij=exp(−‖s_i−s_j‖²/(2h²))`, có đường chéo, `u_i=1/Σ_j A_ij`, `ñ=Σu_i`, `n_eff=max(ñ−1,0)`, `ϖ(t)=t/(t+2)`, `γ=ϖ(n_eff)`, `ω=‖r‖²/(‖r‖²+ε₂)`, `ϑ=(1/n_eff,A+1/n_eff,B)^−1` hoặc 0 nếu một phía bằng 0. h là EMA 0,99 của phân vị khoảng cách cùng ID thứ 10; ε₂ = 0,1 × EMA khoảng cách bình phương cùng ID; ρ̄ = EMA chi phí population chuẩn hóa khác ID. Stats và trọng số detach. | 0 |
| Relation Encoder | Token `f=[κ/sqrt(‖κ‖²+ε₂), log(‖r‖²+ε₂)−EMA_log, ρ̂₀]` có 34 chiều → Linear 34→128, GELU, Linear 128→128. Tạo `n(n−1)` token theo hướng, loại đường chéo. | 20.992 |
| Personal Memory | `[E,T,128]` → 2 SAB pre-LN, 4 head ×32, FFN 128→256→128 GELU, residual → PMA cross-attention với 4 seed học được, FFN/LN → `M[E,4,128]`. Thêm log(u_i u_j đã chuẩn hóa mean=1) tại key, padding = −∞. Không positional embedding. Không gọi attention khi không có quan hệ hiệu dụng, trả M=0 và γ=0. | 398.208 |
| Personal Operator | `[s,flatten(M)]` 768→512 GELU→256 init zero → `Y[...,32,8]`. `ΔZ=tanh(‖Y‖_F)Y/‖Y‖_F`, scale giới hạn bằng 1 tại 0; `Z=ζ+γΔZ`. | 525.056 |
| Internal Gain | `Δown=(c_ζ−c_Z)/(‖r‖²+ε₂)` tại cùng s, r, G. Giữ dấu của gain. | 0 |
| Cross Gain | `p_ab∝d_ab exp(−x_ab/τ)`, normalize trên cả cặp thật, detach. `Tcr(A→B)=Σ p_ab Δown(r_ab;s_a,M_A)`; `gcr=γ_A Tcr(A→B)+γ_B Tcr(B→A)`. Tổng trọng số 0 thì T=0. | 0 |
| Within Gain | `π_bb′∝u_b u_b′ ω(r_bb′)`, normalize trên cặp có hướng trong B, dùng M_A tại nguồn B và ngược lại. `gin=(Tin(A→B)+Tin(B→A))/2`. T=0 khi thiếu quan hệ/trọng số. | 0 |
| Verification Head | `score=score₀+w₂gcr+w₃ϖ(ϑ)gin`. w₂/w₃ softplus init 1; sigmoid để xuất score phụ, BCE dùng logit. Hai scalar phụ w′, c′ thuộc B. Cộng 68 ở A thành 72. | 4 |
| Personal Loss | `L_B=BCEWithLogits(detach(score₀)+gain,y)+0,5 Lpers+0,2 Lop`. Lpers chỉ khi mỗi bên ≥2 ảnh, BCE của `w′ϖ(ϑ)gin+c′` chia `2p̂(y|bin(dNN))`; `dNN=min‖s_a−s_b‖`; EMA 16 bin phân vị, có fallback/sàn dương. `Q(Z)=Z solve(ZᵀZ+0,05I,Zᵀ)`; `Lop=max(0,‖Q1−Q2‖²_F−‖Q1−Q3‖²_F+0,5)` tại cùng query, hai memory cùng ID rời ảnh và memory khác ID. | 0 |

## Tensor, detach và kiểm thử tích hợp (tr. 9–10, 13)

Mỗi iteration chính thức có 32×8 ảnh, `[256,512]→[256,256]`, tính G `[256,256,32]`, ζ `[256,32,8]` và B theo ảnh duy nhất. Gather 64 episode với mask bool, A `[64,5,256]`, B `[64,3,256]`; token có trần 20/6, memory `[64,4,128]`. Các tổ hợp nguồn/memory cho operator có shape `[64,5 hoặc 3,32,8]`. Quan hệ chéo `[64,5,3,256]`, nội bộ `[64,5,5,256]` / `[64,3,3,256]`; score và y `[64]`. Loại padding khỏi evidence, attention, loss và metric. Tái sử dụng factor theo nguồn/operator, giữ tính toán trong không gian 32/8 khi có thể.

Khối B nhận s/G/ζ/score₀/p_ab đã detach, cùng evidence detach. LA chỉ cập nhật A, LB chỉ cập nhật B; ở 2b một backward tổng là đủ. Test backward từng loss và tổng, hoán vị ảnh, đổi A/B, padding, tất cả ảnh trùng, N=1 mỗi phía, soft-min fallback và gradient khác 0 ở Y=0. P0 dùng cùng checkpoint với γ=0 và phải cho score=score₀; A nhiều ảnh, B một ảnh chỉ cho phép kênh chéo A→B.

Các giá trị cần chốt trong config trước smoke/pilot gồm cách init P, ε₀, EMA ngoài h, floor, VICReg và trọng số R, khởi tạo w′/c′, chi tiết PMA/LN và cách ràng τ. Kiểm đếm tham số PMA thực tế và ghi sai khác nếu có. Tên τ, κ của head và κ của ridge phải phân biệt trong code.
