using GLMakie

const NX, NY, NZ = 96, 48, 48
const C = ((0,0,0),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1),
  (1,1,0),(-1,-1,0),(1,-1,0),(-1,1,0),(1,0,1),(-1,0,-1),(1,0,-1),(-1,0,1),
  (0,1,1),(0,-1,-1),(0,1,-1),(0,-1,1))
const W = Float32.((1/3, ntuple(_->1/18, 6)..., ntuple(_->1/36, 12)...))
opp(i) = i == 1 ? 1 : iseven(i) ? i+1 : i-1

function feq(i, ρ, ux, uy, uz)
    cu = C[i][1]*ux + C[i][2]*uy + C[i][3]*uz
    W[i]*ρ*(1 + 3cu + 4.5f0*cu^2 - 1.5f0*(ux^2+uy^2+uz^2))
end

function step!(g, f, solid, speed, U, τ)
    Fx = zeros(Float32, NZ)
    Threads.@threads for z in 1:NZ
        for y in 1:NY, x in 1:NX
            if solid[x,y,z]
                speed[x,y,z] = 0
                continue
            end
            src(i) = (x-C[i][1], mod1(y-C[i][2], NY), mod1(z-C[i][3], NZ))
            fin = ntuple(Val(19)) do i
                a, b, c = src(i)
                a < 1  ? feq(i, 1f0, U, 0f0, 0f0) :  # wlot
                a > NX ? f[i,x,y,z] :                # wylot
                solid[a,b,c] ? f[opp(i),x,y,z] :     # odbicie
                f[i,a,b,c]
            end
            for i in 2:19                            # siła na model
                a, b, c = src(i)
                if 1 <= a <= NX && solid[a,b,c]
                    j = opp(i)
                    Fx[z] += 2 * f[j,x,y,z] * C[j][1]
                end
            end
            ρ = sum(fin)
            ux = sum(ntuple(i->fin[i]*C[i][1], Val(19)))/ρ
            uy = sum(ntuple(i->fin[i]*C[i][2], Val(19)))/ρ
            uz = sum(ntuple(i->fin[i]*C[i][3], Val(19)))/ρ
            for i in 1:19
                g[i,x,y,z] = fin[i] - (fin[i]-feq(i,ρ,ux,uy,uz))/τ
            end
            speed[x,y,z] = sqrt(ux^2+uy^2+uz^2)
        end
    end
    sum(Fx)
end

function main()
    # model: kula o promieniu 8
    solid = [(x-28)^2+(y-24)^2+(z-24)^2 <= 64 for x in 1:NX, y in 1:NY, z in 1:NZ]
    A = count(any(solid, dims=1))   # pole czołowe
    f = [feq(i,1f0,0.08f0,0f0,0f0) for i in 1:19, x in 1:NX, y in 1:NY, z in 1:NZ]
    g = copy(f)
    speed = zeros(Float32, NX, NY, NZ)

    fig = Figure(size=(1000,700))
    title = Observable("Cd = -")
    data = Observable(zeros(Float32, NX, NY, NZ))
    ax = Axis3(fig[1,1]; title, aspect=:data)
    volume!(ax, data; algorithm=:absorption, absorption=4f0,
        colorrange=(0, 0.08),
        colormap=[(:blue, 0.0), (:cyan, 0.3), (:red, 1.0)])
    pts = [Point3f(I.I .- 0.5) for I in findall(solid)]
    meshscatter!(ax, pts; markersize=0.7, color=:gray)

    btn = Button(fig[2,1], label="Start / Stop", tellwidth=false)
    sl = Slider(fig[3,1], range=0.02:0.01:0.1, startvalue=0.08)
    running = Observable(false)
    on(_ -> running[] = !running[], btn.clicks)
    display(fig)

    n = 0
    while events(fig).window_open[]
        if running[]
            U = Float32(sl.value[])
            F = step!(g, f, solid, speed, U, 0.56f0)
            f, g = g, f
            if (n += 1) % 10 == 0
                data[] = ifelse.(solid, 0f0, abs.(speed .- U))
                title[] = "U = $U, Cd = $(round(F/(0.5f0*U^2*A), digits=2))"
            end
        end
        sleep(0.001)
    end
end

main()
