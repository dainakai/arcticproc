using ParticleHolography
using Images
using Glob
using Statistics
using StatsBase
using ProgressMeter
using CUDA

# CUDA kernel to update votevol
# function kernel(votevol, nimg, width, height)
#     x = (blockIdx().x - 1) * blockDim().x + threadIdx().x
#     y = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    
#     if x <= width && y <= height
#         val = nimg[y, x] + 1
#         CUDA.@atomic votevol[val, y, x] += 1
#     end
#     return
# end

# function rawmake_background_cuda(grayimglist)
#     # Initialize CUDA array
#     img_size = size(grayimglist[1])
#     votevol = CUDA.zeros(Int32, (256, img_size...))
#     threads = (32, 32)
#     blocks = ceil.(Int, img_size ./ threads)
#     # Process each image
#     for img in grayimglist
#         nimg = Int32.(reinterpret.(UInt8, img))
#         nimg_gpu = CuArray(nimg)
        
#         @cuda threads=threads blocks=blocks kernel(votevol, nimg_gpu, img_size[1], img_size[2])
#     end
    
#     # Find mode values
#     background = Array{Float64}(undef, img_size)
#     votevol_cpu = Array(votevol)
#     max_indices = argmax(votevol_cpu, dims=1)[1, :, :]
    
#     for i in 1:img_size[1], j in 1:img_size[2]
#         background[i, j] = (max_indices[i, j][1] - 1.0) / 255.0
#     end
    
#     return background
# end

# Juliaは列優先なので、threadIdx().x -> 第一添字(i)に割り当てる
function kernel_vote!(votevol, nimg, H, W)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x  # row (y)
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y  # col (x)

    if i <= H && j <= W
        @inbounds val = Int(nimg[i, j]) + 1  # 1..256
        @inbounds votevol[val, i, j] += Int32(1)  # atomic不要
    end
    return
end

# 1画素ごとに bins(=256) を走査して最頻値（argmax）を求める
function kernel_argmax!(out_u8, votevol, H, W, B)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if i <= H && j <= W
        maxv = Int32(-1)
        arg  = Int32(1)
        @inbounds for b in 1:B
            v = votevol[b, i, j]
            if v > maxv
                maxv = v
                arg  = Int32(b)
            end
        end
        @inbounds out_u8[i, j] = UInt8(arg - 1)  # 0..255
    end
    return
end

function rawmake_background_cuda(grayimglist)
    # 画像サイズ（H, W）
    H, W = size(grayimglist[1])
    B = 256

    # 票ボリューム（bins × H × W）。GPU上に確保
    votevol = CUDA.zeros(Int32, B, H, W)

    # スレッド・ブロック構成：第一添字優先で合流しやすく
    threads = (32, 32)
    blocks  = (cld(H, threads[1]), cld(W, threads[2]))

    # 入力画像を詰める作業用バッファ（GPU）
    nimg_gpu = CuArray{UInt8}(undef, H, W)

    # すべての画像を順に投票
    @showprogress for img in grayimglist
        # ---- 入力を UInt8[H,W] へ揃える（0..255）
        # 例: もともとUInt8ならそのまま、0..1の浮動小数ならスケール
        if eltype(img) === UInt8
            copyto!(nimg_gpu, img)
        else
            # 0..1のFloat/Fixedならこちら（Images.jlのN0f8等にも対応しやすい）
            nimg_u8 = round.(UInt8, clamp.(Float32.(img) .* 255, 0, 255))
            copyto!(nimg_gpu, nimg_u8)
        end
        # ---- 投票
        @cuda threads=threads blocks=blocks kernel_vote!(votevol, nimg_gpu, H, W)
    end

    CUDA.synchronize()  # ここまでで全投票を終える

    # GPU上で最頻値（0..255）を算出
    mode_u8 = CuArray{UInt8}(undef, H, W)
    @cuda threads=threads blocks=blocks kernel_argmax!(mode_u8, votevol, H, W, B)
    CUDA.synchronize()

    # 最後に H×W だけをホストへ転送して 0..1 の Float64 へ
    mode_host = Array(mode_u8)
    background = Array{Float64}(undef, H, W)
    @. background = mode_host / 255.0
    return background
end

function load_gray(path::String)
    out = Float64.(channelview(Gray.(load(path))))
end

function backrem()
    date = "251202"
    scenenum = 5
    emptyscene = 3

    path1 = replace(joinpath(date, "00_img", "C002H001S" * lpad(scenenum, 4, '0'), "*.png"), '\\' => '/')
    path2 = replace(joinpath(date, "00_img", "C001H001S" * lpad(scenenum, 4, '0'), "*.png"), '\\' => '/')

    savedir1 = joinpath(date, "01_bkgrem", "C002H001S" * lpad(scenenum, 4, '0'))
    savedir2 = joinpath(date, "01_bkgrem", "C001H001S" * lpad(scenenum, 4, '0'))
    !isdir(savedir1) && mkpath(savedir1)
    !isdir(savedir2) && mkpath(savedir2)

    files1 = load_gray.(glob(path1))
    files2 = load_gray.(glob(path2))

    empty_path1 = replace(joinpath(date, "00_img", "C002H001S" * lpad(emptyscene, 4, '0'), "*.png"), '\\' => '/')
    empty_path2 = replace(joinpath(date, "00_img", "C001H001S" * lpad(emptyscene, 4, '0'), "*.png"), '\\' => '/')
    back1 = mean(load_gray.(glob(empty_path1)))
    back2 = mean(load_gray.(glob(empty_path2)))
    mb1 = mean(back1)
    mb2 = mean(back2)

    @showprogress for (idx, (file1, file2)) in enumerate(zip(files1, files2))
        img1 = file1 .- back1 .+ mb1
        img2 = file2 .- back2 .+ mb2

        img1 .= clamp.(img1, 0.0, 1.0)
        img2 .= clamp.(img2, 0.0, 1.0)

        save(joinpath(savedir1, lpad(idx, 6, '0') * ".png"), img1)
        save(joinpath(savedir2, lpad(idx, 6, '0') * ".png"), img2)
    end
end

backrem()
