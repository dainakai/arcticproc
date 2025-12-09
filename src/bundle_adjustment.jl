using ParticleHolography
using CUDA
using Images
using Glob
using DelimitedFiles
using YAML
using Plots
using Statistics

function tamura(vol)
    slice = size(vol, 3)
    tamura = zeros(slice)
    for i in 1:slice
        tamura[i] = std(vol[:, :, i])/mean(vol[:, :, i])
    end
    return tamura
end

function focalcheck(img1, img2, z0, z1, Δz, slices, λ, datlen, Δx, savedir)
    # Prepare the transfer functions
    d_sqr = cu_transfer_sqrt_arr(datlen, λ, Δx)
    d_tf = cu_transfer(-z0, datlen, λ, d_sqr)
    d_tf2 = cu_transfer(-z1, datlen, λ, d_sqr)
    d_slice = cu_transfer(-Δz, datlen, λ, d_sqr)

    # # Make a wavefront
    d_wavefront1 = cu_gabor_wavefront(img1)
    d_wavefront2 = cu_gabor_wavefront(img2)

    d_vol1 = cu_get_reconst_vol(d_wavefront1, d_tf, d_slice, slices)
    d_vol2 = cu_get_reconst_vol(d_wavefront2, d_tf2, d_slice, slices)

    tamura1 = tamura(Array(d_vol1))
    tamura2 = tamura(Array(d_vol2))

    plot(tamura1, label="cam1 peak = $(argmax(tamura1)*Δz + z0)")
    plot!(tamura2, label="cam2 peak = $(argmax(tamura2)*Δz + z1)")

    savefig(joinpath(savedir, "tamura.png"))

    save(joinpath(savedir, "cam1focalcheck.png"), Array(clamp.(d_vol1[:,:,argmax(tamura1)], 0, 1)))
    save(joinpath(savedir, "cam2focalcheck.png"), Array(clamp.(d_vol2[:,:,argmax(tamura2)], 0, 1)))

    dist1 = argmax(tamura1)*Δz + z0
    dist2 = argmax(tamura2)*Δz + z1

    diff = dist1*1.5 - dist2

    println("Difference: ", diff)
    println("正なら後ろに、負なら前に")

    println("Camera 1 best focus distance: ", dist1)
    println("Camera 2 best focus distance: ", dist2)
    println("Distance between cameras: ", dist2 - dist1)

    return dist1, dist2-dist1
end

function bundle_adjustment()
    # Load hologram
    scenenum = 5
    date = "251203"
    path1 = replace(joinpath(date, "00_img", "C002H001S" * lpad(scenenum, 4, '0'), "*.png"), '\\' => '/')
    path2 = replace(joinpath(date, "00_img", "C001H001S" * lpad(scenenum, 4, '0'), "*.png"), '\\' => '/')
    savedir = joinpath(date, "02_calibration", "C000H001S" * lpad(scenenum, 4, '0'))
    mkpath(savedir)

    display(path1)
    img1 = cu(load_gray2float(glob(path1)[1]))
    img2 = cu(load_gray2float(glob(path2)[1]))

    variables = YAML.load_file(joinpath(date, "variables.yaml"))

    # Parameters
    λ = variables["lambda"] # Wavelength [μm] 
    Δx = variables["dx"] # Pixel size [μm]
    # z0 = dist1 # Optical distance between the hologram and the front surface of the reconstruction volume [μm]
    # prz = dist2
    Δz = 10.0 # Optical distance between the reconstructed slices [μm]
    datlen = variables["datlen"] # Data length
    slices = 10 # Number of slices

    z0f = 58000.0 # Optical distance between the hologram and the front surface of the reconstruction volume [μm]
    z1f = 54000.0 # Optical distance between the hologram and the front surface of the reconstruction volume [μm]
    Δzf = 10.0 # Optical distance between the reconstructed slices [μm]
    slicesf = 500 # Number of slices

    dist1, dist2 = focalcheck(img1, img2, z0f, z1f, Δzf, slicesf, λ, datlen, Δx, joinpath(date, "02_calibration", "C000H001S" * lpad(scenenum, 4, '0')))
    focalfilename = joinpath(date, "02_calibration", "C000H001S" * lpad(scenenum, 4, '0'), "focal_adjustment.txt")

    open(focalfilename, "w") do io
        writedlm(io, [dist1, dist2])
    end

    z0 = dist1
    prz = dist2

    # Prepare the transfer functions
    d_sqr = cu_transfer_sqrt_arr(datlen, λ, Δx)
    d_tf = cu_transfer(-z0, datlen, λ, d_sqr)
    d_tf2 = cu_transfer(-z0-prz, datlen, λ, d_sqr)
    d_slice = cu_transfer(-Δz, datlen, λ, d_sqr)

    # Make a wavefront
    d_wavefront1 = cu_gabor_wavefront(img1)
    d_wavefront2 = cu_gabor_wavefront(img2)

    # Reconstruction
    d_xyproj1 = Array(cu_get_reconst_xyprojection(d_wavefront1, d_tf, d_slice, slices))
    d_xyproj2 = Array(cu_get_reconst_xyprojection(d_wavefront2, d_tf2, d_slice, slices))

    # Save the result
    filename1 = joinpath(date, "02_calibration", "C000H001S" * lpad(scenenum, 4, '0'), "cam2_$z0.png")
    filename2 = joinpath(date, "02_calibration", "C000H001S" * lpad(scenenum, 4, '0'), "cam1_$prz.png")

    save(filename1, d_xyproj1)
    save(filename2, d_xyproj2)

    coeffs = get_distortion_coefficients(d_xyproj1, d_xyproj2, verbose=true)

    # Save the coefficients
    filename = joinpath(date, "02_calibration", "C000H001S" * lpad(scenenum, 4, '0'), "coeffs.txt")

    open(filename, "w") do io
        writedlm(io, coeffs)
    end

end

bundle_adjustment()