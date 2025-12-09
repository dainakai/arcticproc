using Images
using CUDA
using ParticleHolography
using Plots

function tamura(plane)
    μ = mean(plane)
    σ = std(plane)
    return σ / μ
end

function main()
    date = "251203"
    bundlenum = 5
    scenenum = 11

    savedir = joinpath(date, "03_2dreconst", "C000H001S"*lpad(scenenum, 4, '0'))
    mkpath(savedir)

    coeffs = readdlm(joinpath(date, "02_calibration", "C000H001S"*lpad(bundlenum, 4, '0'), "coeffs.txt"))[:,1]
    focaldists = readdlm(joinpath(date, "02_calibration", "C000H001S"*lpad(bundlenum, 4, '0'), "focal_adjustment.txt"))[:,1]

    path1 = glob(replace(joinpath(date, "00_img", "C002H001S"*lpad(scenenum, 4, '0'), "*.png"), "\\"=>"/"))[1]
    path2 = glob(replace(joinpath(date, "00_img", "C001H001S"*lpad(scenenum, 4, '0'), "*.png"), "\\"=>"/"))[1]

    variables = YAML.load_file(joinpath(date, "variables.yaml"))

    # Parameters
    λ = variables["lambda"] # Wavelength [μm] 
    Δx = variables["dx"] # Pixel size [μm]
    Δz = variables["dz"] # Optical distance between the reconstructed slices [μm]
    datlen = variables["datlen"]*2 # Data length
    # slices = variables["slices"] # Number of slices
    slices = 100
    z0 = focaldists[1] - 1000.0 .+ 85000.0

    prz = focaldists[2]
    priter = 30 # Number of iterations of the Gerchberg-Saxton algorithm

    # Prepare the transfer functions
    d_sqr = cu_transfer_sqrt_arr(datlen, λ, Δx)
    d_tf = cu_transfer(-z0, datlen, λ, d_sqr)
    d_slice = cu_transfer(-Δz, datlen, λ, d_sqr)
    d_pr = cu_transfer(prz, datlen, λ, d_sqr)
    d_pr_inv = cu_transfer(-prz, datlen, λ, d_sqr)

    img1 = load_gray2float(path1)
    img2 = quadratic_distortion_correction(load_gray2float(path2), coeffs)
    img1 = pad_with_mean(img1, 2048) |> cu
    img2 = pad_with_mean(img2, 2048) |> cu

    # Make a wavefront
    d_holo = cu_phase_retrieval_holo(img1, img2, d_pr, d_pr_inv, priter, datlen)

    d_vol = cu_get_reconst_vol(d_holo, d_tf, d_slice, slices)[513:1536, 513:1536, :]
    tamuraseries = [tamura(Array(d_vol[:,:,i])) for i in 1:slices]

    reconstplane = Array(d_vol[:,:,argmax(tamuraseries)])

    d_gaborholo = cu_gabor_wavefront(img1)
    d_gaborvol = cu_get_reconst_vol(d_gaborholo, d_tf, d_slice, slices)[513:1536, 513:1536, :]
    gaborplane = Array(d_gaborvol[:,:,argmax(tamuraseries)])

    save(joinpath(savedir, "focal_pr.png"), reconstplane)
    save(joinpath(savedir, "focal_gabor.png"), gaborplane)

    p = plot()
    gabortamuraseries = [tamura(Array(d_gaborvol[:,:,i])) for i in 1:slices]
    plot!(p, (1:slices).*Δz .+ z0, tamuraseries, xlabel="Depth [μm]", ylabel="Tamura coefficient", label="Phase retrieval")
    plot!(p, (1:slices).*Δz .+ z0, gabortamuraseries, label="Gabor")
    savefig(p, joinpath(savedir, "focalcheck_tamura.png"))
end

main()